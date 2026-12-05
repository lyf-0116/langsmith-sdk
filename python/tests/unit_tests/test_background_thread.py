"""Unit tests for the tracing background threads."""

import os
import threading
import uuid
from queue import PriorityQueue, Queue
from unittest import mock

from bench.hybrid_tracing import FakeClient, make_batches
from langsmith import utils as ls_utils
from langsmith._internal import _background_thread as bt
from langsmith._internal._background_thread import TracingQueueItem
from langsmith._internal._operations import serialize_run_dict
from langsmith.client import Client, ReplicaAuth


def _run_op(operation: str, run_id: uuid.UUID):
    run_id_str = str(run_id)
    return serialize_run_dict(
        operation,
        {
            "id": run_id_str,
            "trace_id": run_id_str,
            "dotted_order": f"20231201T120000000000Z{run_id_str}",
            "session_name": "Session Name",
            "name": "run",
            "run_type": "llm",
            "inputs": {"messages": [{"role": "user", "content": "hello"}]},
            "outputs": {"text": "hi"},
        },
    )


def _make_client() -> Client:
    with mock.patch.dict(os.environ, {"LANGSMITH_API_KEY": "test-key"}, clear=False):
        return Client(auto_batch_tracing=True)


def test_queue_item_orders_post_before_patch_at_same_priority():
    """A run's post leaves the queue before its patch at equal dotted_order."""
    run_id = uuid.uuid4()
    post = _run_op("post", run_id)
    patch = _run_op("patch", run_id)
    queue: PriorityQueue = PriorityQueue()
    # Enqueue the patch first: ordering must come from the item, not arrival.
    queue.put(TracingQueueItem("same", patch))
    queue.put(TracingQueueItem("same", post))
    assert queue.get().item.operation == "post"
    assert queue.get().item.operation == "patch"


def test_run_order_gate_holds_patches_until_posts_finish():
    gate = bt.RunOrderGate()
    run_id = uuid.uuid4()
    patch_item = TracingQueueItem("p", _run_op("patch", run_id))
    # Gate keys are op.id, which is the run id string from the payload.
    run_key = str(run_id)

    # No unacknowledged post: nothing is held.
    assert not gate.has_unacked_posts(run_key)

    # One post item per destination: all must finish before the release.
    gate.register_posts(run_key, 2)
    assert gate.has_unacked_posts(run_key)
    gate.hold_items([patch_item])
    assert gate.posts_finished({run_key: 1}) == []
    assert gate.has_unacked_posts(run_key)
    assert gate.posts_finished({run_key: 1}) == [patch_item]
    assert not gate.has_unacked_posts(run_key)

    # Unknown run ids are ignored.
    assert gate.posts_finished({uuid.uuid4(): 1}) == []


def test_run_order_gate_release_all_returns_held_patches():
    gate = bt.RunOrderGate()
    run_id = uuid.uuid4()
    patch_item = TracingQueueItem("p", _run_op("patch", run_id))
    gate.register_posts(str(run_id), 1)
    gate.hold_items([patch_item])
    assert gate.release_all() == [patch_item]
    assert not gate.has_unacked_posts(str(run_id))
    assert gate.release_all() == []


@mock.patch("langsmith.client._tracing_control_thread_func")
def test_drain_keeps_post_and_patch_in_same_batch(mock_thread):
    """Same-batch post+patch still drain together so they combine into one."""
    client = _make_client()
    try:
        run_id = uuid.uuid4()
        dotted = f"20231201T120000000000Z{run_id}"
        client._enqueue_op(dotted, _run_op("post", run_id), [ReplicaAuth()])
        client._enqueue_op(dotted, _run_op("patch", run_id), [ReplicaAuth()])

        assert client.tracing_queue is not None
        batch = bt._tracing_thread_drain_queue(
            client.tracing_queue, limit=100, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch] == ["post", "patch"]
        for _ in batch:
            client.tracing_queue.task_done()
    finally:
        client.cleanup(timeout=0)


@mock.patch("langsmith.client._tracing_control_thread_func")
def test_patch_waits_for_post_batch_across_batches(mock_thread):
    """Split-batch regression: a patch is not sent before its post is sent.

    The post and the patch share a dotted_order, so without the gate the
    patch can land in a later batch that a parallel sub-thread sends first,
    leaving the server with an empty shell run that never gets outputs, end
    time or token counts.
    """
    client = _make_client()
    try:
        run_id = uuid.uuid4()
        dotted = f"20231201T120000000000Z{run_id}"
        client._enqueue_op(dotted, _run_op("post", run_id), [ReplicaAuth()])
        client._enqueue_op(dotted, _run_op("patch", run_id), [ReplicaAuth()])

        # A tiny size limit splits the post and the patch across batches.
        assert client.tracing_queue is not None
        batch = bt._tracing_thread_drain_queue(
            client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch] == ["post"]

        # The patch is held back while its post is unsent.
        assert (
            bt._tracing_thread_drain_queue(
                client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
            )
            == []
        )

        sent = []
        with mock.patch.object(
            Client, "_multipart_ingest_ops", lambda self, ops, **kw: sent.extend(ops)
        ):
            bt._tracing_thread_handle_batch(
                client, client.tracing_queue, batch, use_multipart=True
            )
        assert [op.operation for op in sent] == ["post"]

        # Confirming the post's batch released the patch back onto the queue.
        batch2 = bt._tracing_thread_drain_queue(
            client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch2] == ["patch"]
        for _ in batch2:
            client.tracing_queue.task_done()
    finally:
        client.cleanup(timeout=0)


@mock.patch("langsmith.client._tracing_control_thread_func")
def test_failed_post_batch_still_releases_patches(mock_thread):
    """A failed post send must not trap the run's patches forever."""
    client = _make_client()
    try:
        run_id = uuid.uuid4()
        dotted = f"20231201T120000000000Z{run_id}"
        client._enqueue_op(dotted, _run_op("post", run_id), [ReplicaAuth()])
        client._enqueue_op(dotted, _run_op("patch", run_id), [ReplicaAuth()])

        assert client.tracing_queue is not None
        batch = bt._tracing_thread_drain_queue(
            client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch] == ["post"]
        assert (
            bt._tracing_thread_drain_queue(
                client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
            )
            == []
        )

        with mock.patch.object(
            Client,
            "_multipart_ingest_ops",
            mock.Mock(side_effect=RuntimeError("boom")),
        ):
            bt._tracing_thread_handle_batch(
                client, client.tracing_queue, batch, use_multipart=True
            )

        # The patch was released despite the failure, so its data can still
        # land (the server upserts it) instead of being held forever.
        batch2 = bt._tracing_thread_drain_queue(
            client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch2] == ["patch"]
        for _ in batch2:
            client.tracing_queue.task_done()
    finally:
        client.cleanup(timeout=0)


@mock.patch("langsmith.client._tracing_control_thread_func")
def test_post_dropped_on_full_queue_does_not_trap_patches(mock_thread):
    """A post dropped by a full queue still settles its gate entry."""
    with mock.patch.dict(
        os.environ,
        {"LANGSMITH_API_KEY": "test-key", "LANGSMITH_TRACING_QUEUE_MAX_SIZE": "2"},
        clear=False,
    ):
        ls_utils.get_env_var.cache_clear()
        client = Client(auto_batch_tracing=True)
    ls_utils.get_env_var.cache_clear()
    try:
        first_run_id = uuid.uuid4()
        dotted = f"20231201T120000000000Z{first_run_id}"
        client._enqueue_op(dotted, _run_op("post", first_run_id), [ReplicaAuth()])
        client._enqueue_op(dotted, _run_op("patch", first_run_id), [ReplicaAuth()])

        # The queue is now full. A second run's post is dropped; its gate
        # entry must be settled immediately so its patch is not stuck.
        second_run_id = uuid.uuid4()
        dotted2 = f"20231201T120000000000Z{second_run_id}"
        client._enqueue_op(dotted2, _run_op("post", second_run_id), [ReplicaAuth()])
        client._enqueue_op(dotted2, _run_op("patch", second_run_id), [ReplicaAuth()])

        gate = client._run_order_gate
        assert gate is not None
        assert gate._unacked_posts == {str(first_run_id): 1}
        assert gate._held_patches == {}
    finally:
        client.cleanup(timeout=0)


@mock.patch("langsmith.client._tracing_control_thread_func")
def test_flush_releases_patches_whose_post_never_finished(mock_thread):
    """flush() releases held patches whose post never reported finished."""
    client = _make_client()
    try:
        run_id = uuid.uuid4()
        dotted = f"20231201T120000000000Z{run_id}"
        client._enqueue_op(dotted, _run_op("post", run_id), [ReplicaAuth()])
        client._enqueue_op(dotted, _run_op("patch", run_id), [ReplicaAuth()])

        # The post leaves the queue but its finish report is lost, so the
        # patch is held by the gate at drain time and only flush releases it.
        assert client.tracing_queue is not None
        batch = bt._tracing_thread_drain_queue(
            client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
        )
        assert [item.item.operation for item in batch] == ["post"]
        client.tracing_queue.task_done()
        assert (
            bt._tracing_thread_drain_queue(
                client.tracing_queue, max_size_bytes=1, gate=client._run_order_gate
            )
            == []
        )

        client.flush(timeout=0.5)

        assert client.tracing_queue.qsize() == 1
        assert client.tracing_queue.get_nowait().item.operation == "patch"
        client.tracing_queue.task_done()
    finally:
        client.cleanup(timeout=0)


def test_hybrid_mode_spawns_no_threads_per_batch(monkeypatch):
    """Handling a batch must not start OS threads.

    Brittle on purpose. If a change adds a helper thread back to this path, this
    fails and the trade-off gets discussed instead of the churn creeping back.
    Counting starts rather than comparing threading.active_count() matters: a
    helper that is joined before the handler returns leaves the count unchanged.
    """
    started: list[str] = []
    real_start = threading.Thread.start

    def counting_start(self):
        started.append(self.name)
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", counting_start)

    client = FakeClient()
    for batch in make_batches(20, ops_per_batch=5):
        bt._hybrid_tracing_thread_handle_batch(
            client, Queue(), batch, use_multipart=True, mark_task_done=False
        )

    assert client.sends == 20  # the sends really happened
    assert started == []  # and cost no threads


def test_hybrid_batch_sends_both_legs_once_and_finishes_the_queue(monkeypatch):
    """Hybrid mode sends each leg exactly once and always drains the queue."""
    sent = []
    monkeypatch.setattr(
        bt, "_tracing_thread_handle_batch", lambda *a, **k: sent.append("langsmith")
    )
    monkeypatch.setattr(
        bt, "_otel_tracing_thread_handle_batch", lambda *a, **k: sent.append("otel")
    )

    batch = make_batches(1, ops_per_batch=1)[0]
    queue: Queue = Queue()
    queue.put(batch[0])

    bt._hybrid_tracing_thread_handle_batch(FakeClient(), queue, batch, True)

    assert sent == ["langsmith", "otel"]  # each leg exactly once
    assert queue.unfinished_tasks == 0  # so flush() cannot hang
