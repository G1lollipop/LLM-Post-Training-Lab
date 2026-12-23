"""An offline Kaggle for the tests. The real client runs and only its HTTP requests are answered here.

The forms of the answers for kernels and quota were recorded from the live service on 23 December 2026: a missing kernel
gives 403, false and empty fields are left out, and lists carry no page token. The dataset answers follow the client's types.
"""
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import requests

STATUS = ("QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "NEW_SCRIPT")


class Service:
    """Accounts are not modelled. `login` False makes every request fail like a wrong or expired login."""
    def __init__(self, owner, blobs):
        self.owner, self.blobs, self.login, self.pushes, self.requests = owner, blobs, True, 0, []
        self.kernels = {f"{owner}/older-kernel": dict(status="COMPLETE", version=1)}
        self.datasets = {}
        self.used, self.reserved = timedelta(), timedelta()
        self.refresh = datetime.now(timezone.utc)+timedelta(days=3)
        self.fault = lambda method, stage: None   # May raise, or return (status, body) instead of the real answer.

    def reply(self, request, status, body, headers=None):
        result = requests.Response()
        result.status_code, result.url, result.request = status, request.url, request
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        result.headers.update({"Content-Type": "application/octet-stream" if isinstance(body, bytes) else "application/json",
                               "Content-Length": str(len(raw)), **(headers or {})})
        result._content = raw
        result.raw = io.BytesIO(raw)
        return result

    def denied(self, what):
        return 403, dict(error=dict(code=403, message=f"Permission '{what}.get' was denied", status="PERMISSION_DENIED"))

    def send(self, session, request, **options):
        if request.url.startswith("https://files.test/"):
            method, body = "File", None
        elif request.url.startswith("https://upload.test/"):
            method, body = "Upload", None
        else:
            assert request.url.startswith("https://api.kaggle.com/v1/"), request.url
            method, body = request.url.split("/")[-1], json.loads(request.body)
        self.requests.append(method)
        result = self.fault(method, "before")
        if result is None:
            result = self.denied("kernels") if not self.login and body is not None else getattr(self, method)(request, body)
            result = self.fault(method, "after") or result
        return self.reply(request, *result)

    def File(self, request, body):
        return 200, Path(unquote(request.url.removeprefix("https://files.test/"))).read_bytes()

    def Upload(self, request, body):
        data = request.body.read()
        (self.blobs/request.url.rsplit("/", 1)[1]).write_bytes(data)
        return 200, {}

    def ListKernels(self, request, body):
        page, size = body.get("page") or 1, body.get("pageSize") or 20
        rows = [dict(ref=ref, title=ref) for ref in self.kernels][(page-1)*size:page*size]
        return 200, dict(kernels=rows) if rows else {}

    def GetKernelSessionStatus(self, request, body):
        found = self.kernels.get(body["userName"]+"/"+body["kernelSlug"])
        return (200, dict(status=found["status"])) if found else self.denied("kernels")

    def SaveKernel(self, request, body):
        self.pushes += 1
        assert len(body["text"]) < 1_000_000 and body["isPrivate"] is True
        old = self.kernels.get(body["slug"], dict(version=0))
        bad = [k for k in body.get("kernelDataSources", []) if k not in self.kernels]
        lost = [d for d in body.get("datasetDataSources", []) if d not in self.datasets]
        self.kernels[body["slug"]] = dict(status="QUEUED", version=old["version"]+1, body=body)
        return 200, {k: v for k, v in dict(ref="/code/"+body["slug"], versionNumber=old["version"]+1, invalidKernelSources=bad,
                                           invalidDatasetSources=lost).items() if v}

    def ListKernelSessionOutput(self, request, body):
        found = self.kernels[body["userName"]+"/"+body["kernelSlug"]]
        paths = sorted(p for p in found.get("output", self.blobs/"none").rglob("*") if p.is_file())
        return 200, dict(files=[dict(url="https://files.test/"+p.as_posix(), fileName=p.relative_to(found["output"]).as_posix())
                                for p in paths], log="[]")

    def GetAcceleratorQuotaStatistics(self, request, body):
        gpu = dict(timeUsed=f"{self.used.total_seconds():.3f}s", timeReserved=f"{self.reserved.total_seconds():.0f}s",
                   totalTimeAllowed="108000s")
        return 200, dict(gpuQuota=gpu, quotaRefreshTime=self.refresh.strftime("%Y-%m-%dT%H:%M:%SZ"))

    def dataset(self, body):
        return self.datasets.get(body["ownerSlug"]+"/"+body["datasetSlug"])

    def GetDatasetStatus(self, request, body):
        found = self.dataset(body)
        return (200, dict(status="READY")) if found else self.denied("datasets")

    def GetDataset(self, request, body):
        return 200, dict(currentVersionNumber=self.dataset(body)["version"])

    def GetDatasetMetadata(self, request, body):
        found = self.dataset(body)
        return 200, dict(info=dict(isPrivate=True) if found["private"] else {})

    def ListDatasetFiles(self, request, body):
        return 200, dict(datasetFiles=[dict(name=n) for n in self.dataset(body)["files"]])

    def DownloadDataset(self, request, body):
        assert body["datasetVersionNumber"] == 1
        request.url = "https://storage.test/"+body["fileName"]+"?signed"    # Where the redirect ends.
        return 200, self.dataset(body)["files"][body["fileName"]].read_bytes()

    def StartBlobUpload(self, request, body):
        token = f"{len(list(self.blobs.iterdir()))}-{body['name']}"
        (self.blobs/token).touch()
        return 200, dict(token=token, createUrl="https://upload.test/"+token)

    def CreateDataset(self, request, body):
        files = {f["token"].split("-", 1)[1]: self.blobs/f["token"] for f in body["files"]}
        self.datasets[body["ownerSlug"]+"/"+body["slug"]] = dict(version=1, private=body["isPrivate"], files=files)
        return 200, dict(ref=body["slug"], status="ok")


def connect(test, service, home):
    """The real client, with an invented key and an empty home folder. No request leaves the process."""
    test.enterContext(patch.object(requests.Session, "send", lambda session, request, **k: service.send(session, request, **k)))
    test.enterContext(patch.dict(os.environ, HOME=str(home), USERPROFILE=str(home), KAGGLE_CONFIG_DIR=str(home),
                                 KAGGLE_USERNAME=service.owner, KAGGLE_KEY="0"*32))
    os.environ.pop("KAGGLE_API_TOKEN", None)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    assert api.config_values["username"] == service.owner
    return api
