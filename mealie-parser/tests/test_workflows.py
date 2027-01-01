"""Workflow backend tests against a fake Kubernetes API: python -m unittest discover -s tests"""
import json
import os
import sys
import unittest

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webui"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(ROOT))

import app  # noqa: E402
from stresskit import webui, workflows  # noqa: E402
from stresskit.output import report_lines  # noqa: E402

ENV = {"RUNNER_IMAGE": "img@sha256:abc", "NAMESPACE": "model-eval", "RUN_BACKEND": "workflow",
       "GPU_LOCK_NAMESPACE": "llm", "GPU_LOCK_CONFIGMAP": "gpu-semaphores", "RUN_SERVICE_ACCOUNT": "mealie-parser-run",
       "MODEL_HOSTS": json.dumps({"m-gpu": "murderbot", "m-mini": "mini"}), "MAX_RUN_SECONDS": "7200",
       "RUNNER_ENV": json.dumps([{"name": "PGHOST", "value": "pg"}])}
WF, PODS = "/apis/argoproj.io/v1alpha1/namespaces/model-eval/workflows", "/api/v1/namespaces/model-eval/pods"


class FakeCluster:
    """Workflows and their pods, with one lock for each host, as Argo does it."""

    def __init__(self):
        self.wfs, self.pods, self.logs, self.calls = {}, {}, {}, []

    def holder(self, key):
        return next((n for n, w in self.wfs.items() if w["_key"] == key and w["status"].get("phase") == "Running"), None)

    def reconcile(self):
        for name, w in self.wfs.items():
            if w["status"].get("phase") in ("Running", "Succeeded", "Failed"):
                continue
            by = self.holder(w["_key"])
            if by:
                w["status"] = {"phase": "Pending", "message": f"Waiting for llm/ConfigMap/gpu-semaphores/{w['_key']} lock. Lock status: 0/1",
                               "synchronization": {"semaphore": {"waiting": [{"holders": [f"model-eval/{by}"]}]}}}
                continue
            w["status"] = {"phase": "Running"}
            meta = w["spec"]["podMetadata"]
            self.pods[name + "-run"] = {"metadata": {"name": name + "-run", "creationTimestamp": "t", "annotations": {},
                                                     "labels": {**meta["labels"], "workflows.argoproj.io/workflow": name}},
                                        "spec": {"nodeName": "n1"}, "status": {"phase": "Running"}}

    def finish(self, name, phase="Succeeded", message=""):
        self.wfs[name]["status"] = {"phase": phase, "message": message, "finishedAt": "2027-01-01T00:00:00Z"}
        self.pods[name + "-run"]["status"]["phase"] = "Succeeded" if phase == "Succeeded" else "Failed"
        self.reconcile()

    def __call__(self, req):
        path, q = req.url.path, dict(req.url.params)
        self.calls.append((req.method, path))
        ok = lambda b, c=200: httpx.Response(c, json=b)  # noqa: E731
        if path == WF and req.method == "POST":
            w = json.loads(req.content)
            w["metadata"]["creationTimestamp"] = f"2027-01-01T00:00:{len(self.wfs):02d}Z"
            w.update(status={}, _key=w["spec"]["synchronization"]["semaphores"][0]["configMapKeyRef"]["key"])
            self.wfs[w["metadata"]["name"]] = w
            self.reconcile()
            return ok(w, 201)
        if path == WF:
            return ok({"items": list(self.wfs.values())})
        if path.startswith(WF + "/"):
            name = path.rsplit("/", 1)[1]
            if name not in self.wfs:
                return ok({"message": "not found"}, 404)
            if req.method == "PATCH":
                self.wfs[name]["metadata"]["annotations"].update(json.loads(req.content)["metadata"]["annotations"])
            if req.method == "DELETE":
                self.pods.pop(name + "-run", None)
                w = self.wfs.pop(name)
                self.reconcile()
                return ok(w)
            return ok(self.wfs[name])
        if path == PODS:
            k, _, v = q["labelSelector"].split(",")[0].partition("=")
            return ok({"items": [p for p in self.pods.values() if p["metadata"]["labels"].get(k) == v]})
        if path.endswith("/log"):
            if q["container"] != "main":
                return ok({"message": "no such container"}, 400)
            lines = self.logs.get(path.split("/")[-2], [])
            return httpx.Response(200, text="\n".join(lines[-int(q.get("tailLines", 10**6)):]))
        if path.startswith(PODS + "/") and req.method == "PATCH":
            p = self.pods[path.rsplit("/", 1)[1]]
            p["metadata"]["annotations"].update(json.loads(req.content)["metadata"]["annotations"])
            return ok(p)
        return ok({"items": []})


class Workflows(unittest.TestCase):
    def setUp(self):
        os.environ.update(ENV)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ENV])
        self.cfg = webui.Config(app.SUITE)
        self.cluster = FakeCluster()
        kube = webui.Kube("http://kube")
        kube.http = httpx.Client(transport=httpx.MockTransport(self.cluster))
        self.runs = workflows.WorkflowRuns(app.SUITE, self.cfg, kube)

    def create(self, **form):
        return self.runs.create({"form": {"model": "m-gpu", "recipes": "3", **form}})["name"]

    def test_manifest(self):
        name = self.create(prompt="line 1\nline 2")
        w = self.cluster.wfs[name]
        t, s = w["spec"]["templates"][0], w["spec"]
        self.assertEqual(s["synchronization"]["semaphores"], [
            {"namespace": "llm", "configMapKeyRef": {"name": "gpu-semaphores", "key": "murderbot"}}])
        self.assertNotIn("name", t["container"])
        self.assertEqual(t["container"]["command"], ["python", "-u", "/stress/mealie_parser.py"])
        self.assertEqual(t["container"]["args"][-2:], ["--jsonl", "--stop-file=/podinfo/stop"])
        self.assertEqual(t["activeDeadlineSeconds"], 7200)
        self.assertNotIn("activeDeadlineSeconds", s)  # would also count the wait for the lock
        self.assertEqual((s["automountServiceAccountToken"], s["executor"]), (False, {"serviceAccountName": "mealie-parser-run"}))
        self.assertEqual(set(s["ttlStrategy"].values()), {self.cfg.ttl})
        self.assertEqual(json.loads(s["podSpecPatch"])["terminationGracePeriodSeconds"], 60)

    def test_lock_follows_the_model(self):
        self.assertEqual(self.cluster.wfs[self.create(model="m-mini")]["_key"], "mini")
        with self.assertRaisesRegex(ValueError, "no GPU lock is known for model 'other'"):
            self.create(model="other")

    def test_argo_variables_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Argo reads"):
            self.create(prompt="use {{unit}}")

    def test_second_run_waits_and_then_starts(self):
        a, b = self.create(), self.create()
        states = {r["name"]: (r["state"], r["reason"]) for r in self.runs.list()}
        self.assertEqual(states[a][0], "running")
        self.assertEqual(states[b], ("waiting", f"waiting for GPU: used by model-eval/{a}"))
        self.assertEqual(self.runs.get(b)["state"], "waiting")
        with self.assertRaises(webui.KubeError):
            self.runs.stop(b)
        self.cluster.finish(a)
        self.assertEqual(self.runs.get(b)["state"], "running")

    def test_result_report_stop_and_delete(self):
        name = self.create()
        rep = {"run_id": "r", "status": "pass", "metrics": {"lines_wrong_count": 0}, "subject": {"target": "m-gpu"}}
        self.cluster.logs[name + "-run"] = ['{"type":"event","t":1,"msg":"hi"}'] + report_lines(rep, {"run_id": "r", "status": "pass"})
        self.runs.stop(name)
        self.assertEqual(self.runs.get(name)["state"], "stopping")
        self.cluster.finish(name)
        got = self.runs.get(name)
        self.assertEqual((got["state"], got["finished"], got["result"]["run_id"]), ("succeeded", "2027-01-01T00:00:00Z", "r"))
        self.assertEqual(self.runs.report(name), rep)
        self.assertEqual(got["live"]["events"][0]["msg"], "hi")
        self.runs.delete(name)
        self.assertEqual(self.runs.list(), [])

    def test_failed_and_foreign_workflows(self):
        name = self.create()
        self.cluster.finish(name, "Failed", "Pod was active on the node longer than the specified deadline")
        self.assertEqual(self.runs.get(name)["state"], "failed")
        self.assertIn("deadline", self.runs.get(name)["reason"])
        self.cluster.wfs["wf-model-switch-x"] = {"metadata": {"name": "wf-model-switch-x", "labels": {}}, "spec": {}, "status": {}, "_key": "x"}
        for call in (self.runs.get, self.runs.delete):
            with self.assertRaises(webui.KubeError):
                call("wf-model-switch-x")

    def test_jobs_stay_the_default_backend(self):
        os.environ.pop("RUN_BACKEND")
        self.assertEqual(webui.Config(app.SUITE).backend, "job")
        self.assertFalse(webui.Runs.queues)


if __name__ == "__main__":
    unittest.main()
