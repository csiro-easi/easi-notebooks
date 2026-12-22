#!python3

# Read NASA Earthdata Cloud data in place with the Open Data Cube.
#
# License: Apache 2.0

"""NASA's DAACs issue S3 credentials that expire after one hour. These functions get
them with an Earthdata login, give them to datacube, and renew them in the background.

    from easi_tools.earthdata import earthdata_login, configure_earthdata_s3

    earthdata_login()                             # asks once, then uses ~/.netrc
    access = configure_earthdata_s3(client=client)
    data = dc.load(product='opera_rtc_s1', ...)
    access.stop()                                 # before reading other products

This is a simple way to use NASA data without keeping a copy of it. Its limits are:
- It only works from AWS us-west-2, while this Python process is running.
- datacube uses one set of credentials at a time, so it reads from one DAAC at a time.
- If a file could not be read (403) before this was set up, GDAL reports the error once
  more. Run the load again.
"""

import functools
import getpass
import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from datacube.utils.rio import set_default_rio_config

EARTHDATA_HOST = 'urs.earthdata.nasa.gov'
ASF_ENDPOINT = 'https://cumulus.asf.alaska.edu/s3credentials'
REGION = 'us-west-2'

RENEW_BEFORE = timedelta(minutes=15)  # Renew when the credentials have this long left
CHECK_SECONDS = 60                    # How often to check, and to retry a failed renewal

logger = logging.getLogger(Path(__file__).stem)
logger.setLevel(logging.INFO)
if not len(logger.handlers):
    logger.addHandler(logging.StreamHandler(sys.stdout))

_active = None  # The access object that is currently renewing, if any


def _saved_login():
    """Return (username, password) from ~/.netrc, or None"""
    return requests.utils.get_netrc_auth(f'https://{EARTHDATA_HOST}')


def _request_credentials(endpoint, login):
    """Return the response from a DAAC s3credentials endpoint, after logging in"""
    with requests.Session() as session:
        r = session.get(endpoint, allow_redirects=False, timeout=30)
        if r.status_code >= 400:
            return r
        # The endpoint redirects to Earthdata Login. Only ever send the password there.
        url = r.headers.get('Location', '')
        if urlparse(url).hostname != EARTHDATA_HOST:
            raise RuntimeError(f'{endpoint} did not redirect to {EARTHDATA_HOST}')
        return session.get(url, auth=login, timeout=30)


def _fetch_credentials(endpoint, login, tries=3):
    """Return the credentials dict from a DAAC s3credentials endpoint"""
    # Error messages leave out the redirect addresses because they contain a login code
    for i in range(tries):
        if i:
            time.sleep(2)
        try:
            r = _request_credentials(endpoint, login)
            problem = f'HTTP {r.status_code}'
        except requests.RequestException as e:
            r, problem = None, type(e).__name__
        if r is not None and r.status_code < 500:
            break
    if r is not None and r.status_code == 401:
        raise PermissionError(
            'Earthdata rejected the username or password. If they came from ~/.netrc, '
            f'correct the "{EARTHDATA_HOST}" entry there.'
        )
    if r is None or r.status_code >= 400:
        raise RuntimeError(f'Could not get credentials from {endpoint} ({problem})')
    try:
        creds = r.json()
        creds['expiration'] = datetime.fromisoformat(creds['expiration'])
    except (ValueError, KeyError):
        raise PermissionError(
            f'No credentials were returned by {endpoint}. Open that address in a browser and '
            'log in once, to accept any terms and authorise the application, then try again.'
        ) from None
    return creds


def earthdata_login(endpoint=ASF_ENDPOINT):
    """Ask for an Earthdata username and password and save them in ~/.netrc.

    Does nothing if ~/.netrc already has a login. The login is checked before it is saved.
    Register for a free account at https://urs.earthdata.nasa.gov
    """
    if _saved_login():
        return
    login = (input('Earthdata username: ').strip(), getpass.getpass('Earthdata password: '))
    _fetch_credentials(endpoint, login)

    path = Path.home() / '.netrc'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(f'\nmachine {EARTHDATA_HOST} login {login[0]} password {login[1]}\n')
    path.chmod(0o600)
    if _saved_login() != login:
        logger.warning(f'The login works but could not be read back from {path}. Check that file.')


class EarthdataS3Access:
    """Keeps datacube supplied with valid credentials. Use configure_earthdata_s3() to make one."""

    def __init__(self, client, endpoint, login, gdal_opts):
        self.client = client
        self.endpoint = endpoint
        self.expires = None
        self._login = login
        self._gdal_opts = gdal_opts
        self._lock = threading.Lock()
        self._stopped = threading.Event()

    def __repr__(self):
        state = 'stopped' if self._stopped.is_set() else 'renewing automatically'
        return f'<EarthdataS3Access: expires {self.expires:%Y-%m-%d %H:%M} UTC, {state}>'

    def renew(self):
        """Get new credentials and give them to this process and all Dask workers"""
        creds = _fetch_credentials(self.endpoint, self._login)
        configure = functools.partial(
            set_default_rio_config,
            aws={
                'region_name': REGION,
                'aws_access_key_id': creds['accessKeyId'],
                'aws_secret_access_key': creds['secretAccessKey'],
                'aws_session_token': creds['sessionToken'],
            },
            cloud_defaults=True,
            **self._gdal_opts,
        )
        with self._lock:
            if self._stopped.is_set():
                return
            configure()
            if self.client is not None:
                # Also runs on workers that join later. The most recent callback runs last.
                self.client.register_worker_callbacks(configure)
            self.expires = creds['expiration'].astimezone(timezone.utc)

    def stop(self):
        """Stop renewing. The current credentials stay in use until they expire or are replaced"""
        self._stopped.set()
        with self._lock:  # Wait for a renewal that is being applied
            pass

    def _run(self):
        while not self._stopped.wait(CHECK_SECONDS):
            if self.client is not None and self.client.status == 'closed':
                self.stop()
            elif datetime.now(timezone.utc) > self.expires - RENEW_BEFORE:
                try:
                    self.renew()
                except Exception as e:
                    logger.warning(
                        f'Could not renew Earthdata credentials (expire {self.expires:%H:%M} UTC), '
                        f'will retry: {e}'
                    )


def configure_earthdata_s3(client=None, endpoint=ASF_ENDPOINT, **gdal_opts):
    """Let dc.load() read a NASA DAAC's S3 buckets, and keep the credentials up to date.

    Use this instead of configure_s3_access(). It does not change the AWS_* environment
    variables, so other S3 access (e.g., the scratch bucket with boto3 or s3fs) still works.

    datacube uses one set of credentials at a time. Before reading products from other
    buckets call stop() on the result, then configure_s3_access().

    :param client: Dask client. Call again if you start a new cluster
    :param endpoint: The s3credentials address of the DAAC. Default is ASF
    :param gdal_opts: Other GDAL options
    :returns: EarthdataS3Access, with .expires, .renew() and .stop()
    """
    global _active
    login = _saved_login()
    if not login:
        raise PermissionError('No Earthdata login found. Run earthdata_login() first.')

    access = EarthdataS3Access(client, endpoint, login, gdal_opts)
    if _active is not None:
        _active.stop()
    access.renew()
    threading.Thread(target=access._run, name='earthdata-s3-renew', daemon=True).start()
    _active = access
    return access
