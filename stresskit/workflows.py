"""Runs as Argo Workflows that hold a GPU lock (RUN_BACKEND=workflow).

The pod is the same as the Job's. The Workflow adds a semaphore on a key of the lock ConfigMap
(GPU_LOCK_NAMESPACE, GPU_LOCK_CONFIGMAP), so a run waits until the GPU of its model is free and
keeps other workflows that use the lock off it. The time limit counts from the start of the pod,
not from the start of the wait, so a run can wait long but cannot hold the GPU for longer.

Config (env): GPU_LOCK_NAMESPACE, GPU_LOCK_CONFIGMAP, RUN_SERVICE_ACCOUNT (the executor's account:
create and patch on workflowtaskresults).
"""
from __future__ import annotations

import json
import os

from . import webui


def workflow_manifest(suite: webui.Suite, name: str, argv: list[str], pod: dict, form: dict, cfg: webui.Config,
                      script: str | None = None, kind: str = "stress") -> dict:
    """The Job's manifest, as a Workflow with one step."""
    if any("{{" in a for a in argv):
        raise ValueError("Argo reads {{ as a variable: remove it from the text")
    job = webui.job_manifest(suite, name, argv, pod, form, cfg, script=script, kind=kind)
    spec = job["spec"]["template"]["spec"]
    container = {k: v for k, v in spec["containers"][0].items() if k != "name"}  # Argo names it "main"
    key = suite.lock_key(webui.validate_argv(suite, argv), cfg)
    return {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": job["metadata"],
        "spec": {
            "entrypoint": "run",
            "serviceAccountName": os.environ.get("RUN_SERVICE_ACCOUNT", "default"),
            "automountServiceAccountToken": False,
            "executor": {"serviceAccountName": os.environ.get("RUN_SERVICE_ACCOUNT", "default")},
            "ttlStrategy": {k: cfg.ttl for k in ("secondsAfterCompletion", "secondsAfterSuccess",
                                                 "secondsAfterFailure")},
            "synchronization": {"semaphores": [{
                "namespace": os.environ.get("GPU_LOCK_NAMESPACE", cfg.namespace),
                "configMapKeyRef": {"name": os.environ.get("GPU_LOCK_CONFIGMAP", "gpu-semaphores"), "key": key}}]},
            "podMetadata": {"labels": dict(suite.run_labels)},
            "podSpecPatch": json.dumps({
                "terminationGracePeriodSeconds": spec["terminationGracePeriodSeconds"],
                "enableServiceLinks": False}),
            "securityContext": spec["securityContext"],
            "volumes": spec["volumes"],
            "templates": [{
                "name": "run",
                "activeDeadlineSeconds": pod["max_run_seconds"],
                "nodeSelector": spec["nodeSelector"],
                "tolerations": spec["tolerations"],
                "container": container,
            }],
        },
    }


def lock_holders(wf: dict) -> list[str]:
    sync = (wf.get("status", {}).get("synchronization") or {}).get("semaphore") or {}
    return [h for w in sync.get("waiting") or [] for h in w.get("holders") or []]


def workflow_state(wf: dict, pod: dict | None, stop_ann: str) -> tuple[str, str]:
    st = wf.get("status") or {}
    phase, msg = st.get("phase") or "", st.get("message") or ""
    if phase == "Succeeded":
        return "succeeded", ""
    if phase in ("Failed", "Error"):
        return "failed", msg
    if phase in ("", "Pending"):
        if "lock" in msg.lower():
            who = ", ".join(lock_holders(wf))
            return "waiting", "waiting for GPU" + (f": used by {who}" if who else "")
        return "starting", msg
    # Running: the pod says more. A pod that has ended while Argo still closes the run is "running".
    state, why = webui.run_state({"spec": {}}, pod, stop_ann)
    return ("running", "") if state in ("succeeded", "failed") else (state, why)


class WorkflowRuns(webui.Runs):
    pod_label = "workflows.argoproj.io/workflow"
    queues = True

    def __init__(self, suite: webui.Suite, cfg: webui.Config, kube: webui.Kube):
        super().__init__(suite, cfg, kube)
        self.jobs = f"/apis/argoproj.io/v1alpha1/namespaces/{cfg.namespace}/workflows"

    def container(self) -> str:
        return "main"

    def state(self, job: dict, pod: dict | None) -> tuple[str, str]:
        return workflow_state(job, pod, self.suite.stop_ann)

    def finished_at(self, job: dict) -> str | None:
        return (job.get("status") or {}).get("finishedAt")

    def manifest(self, name: str, argv: list[str], pod: dict, form: dict, **kw) -> dict:
        return workflow_manifest(self.suite, name, argv, pod, form, self.cfg, **kw)
