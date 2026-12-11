import os
import urllib.request

import h5py

# link to their 444 gb beamformed file. not kept in the repo: export REFERENCE_URL=... before fetching
REFERENCE_URL = os.environ.get("REFERENCE_URL")
HEADERS = {"User-Agent": "curl/8.0"}  # cloudflare 403s python's default user agent


class HTTPRangeFile:
    # read-only file object over http range requests, so h5py only pulls the bytes it touches
    # caches fixed-size blocks since hdf5 makes lots of small metadata reads

    def __init__(self, url, block_size=1 << 20):
        if not url:
            raise ValueError("no url: set REFERENCE_URL to the link for their beamformed reference file")
        self.url = url
        self.block_size = block_size
        self.pos = 0
        self.cache = {}
        self.bytes_fetched = 0
        req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])

    def _block(self, i):
        if i not in self.cache:
            start = i * self.block_size
            end = min(start + self.block_size, self.size) - 1
            req = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req) as r:
                self.cache[i] = r.read()
            self.bytes_fetched += len(self.cache[i])
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos + len(out), self.block_size)
            out += self._block(i)[off:off + n - len(out)]
        self.pos += n
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def open_reference(url=REFERENCE_URL):
    return h5py.File(HTTPRangeFile(url), "r")
