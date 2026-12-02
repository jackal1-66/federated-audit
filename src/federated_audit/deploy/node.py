"""Server and client processes communicating over MQTT.

They run the same code as the simulation (``Client.fit``, ``validate_update``, the registry's
aggregators and the wire format); only the channel is replaced by the broker.

Topics: the server publishes to ``fa/down/<site>/model`` and reads ``fa/up/<site>/update``;
the broker's ACL lets each certificate publish only to its own upload topic. The server
accepts an update only if the sender named in the message equals the site in the topic, so
every update is bound to an authenticated identity.
"""

import time
from typing import Any

import torch

from federated_audit import experiment, registry
from federated_audit.aggregators.base import ClientUpdate, State
from federated_audit.config import ExperimentConfig
from federated_audit.deploy.transport import MqttNode, TransportError
from federated_audit.fl.client import pack
from federated_audit.fl.messages import Message, MessageError, decode, encode
from federated_audit.fl.server import initial_state, validate_update
from federated_audit.seeding import seed_everything


def serve(
    cfg: ExperimentConfig, sites: list[str], node: MqttNode, seed: int, timeout: float
) -> tuple[State, list[dict[str, Any]]]:
    """Run ``cfg.rounds`` rounds with the given sites; return the final state and a log."""
    seed_everything(seed)
    model_fn = registry.model_fn(cfg.model, registry.descriptor(cfg.dataset))
    aggregator = registry.aggregator(cfg.aggregator)
    state = initial_state(model_fn, seed)
    aggregator.setup(state, [n for n, _ in model_fn().named_parameters()], len(sites))
    node.subscribe("fa/up/+/#")
    _wait_until_ready(node, sites, timeout)
    log: list[dict[str, Any]] = []
    for r in range(cfg.rounds):
        started = time.perf_counter()
        sent, received = node.bytes_sent, node.bytes_received
        extras, meta = aggregator.broadcast()
        down = Message(
            "model",
            r,
            "server",
            tensors=pack(state, "model/") | pack(extras, "control/"),
            meta=meta,
        )
        payload = encode(down)
        for site in sites:
            node.publish(f"fa/down/{site}/model", payload)
        updates: dict[str, ClientUpdate] = {}
        while len(updates) < len(sites):
            topic, data = node.receive(timeout)
            if topic.endswith("/ready"):
                continue  # a duplicate answer to a repeated hello
            site = topic.split("/")[2]
            if site not in sites or site in updates:
                raise MessageError(f"unexpected update on {topic}")
            updates[site] = validate_update(decode(data), site, r, state)
        state = aggregator.aggregate(state, [updates[s] for s in sites])
        log.append(
            {
                "round": r,
                "seconds": time.perf_counter() - started,
                "bytes_down": node.bytes_sent - sent,
                "bytes_up": node.bytes_received - received,
            }
        )
    for site in sites:
        node.publish(f"fa/down/{site}/model", encode(Message("stop", cfg.rounds, "server")))
    return state, log


def _wait_until_ready(node: MqttNode, sites: list[str], timeout: float) -> None:
    """Messages to a topic without a subscriber are lost, and clients may start before or
    after the server. So the server keeps sending ``hello`` to every client that has not yet
    answered, and each client answers every ``hello`` with ``ready``."""
    ready: set[str] = set()
    deadline = time.monotonic() + timeout
    while ready != set(sites):
        if time.monotonic() > deadline:
            raise TransportError(f"clients never became ready: {sorted(set(sites) - ready)}")
        for site in sorted(set(sites) - ready):
            node.publish(f"fa/down/{site}/hello", encode(Message("hello", 0, "server")))
        try:
            topic, data = node.receive(2.0)
        except TransportError:
            continue
        site = topic.split("/")[2]
        msg = decode(data)
        if topic != f"fa/up/{site}/ready" or msg.kind != "ready" or msg.sender != site:
            raise MessageError(f"expected a ready message, got {msg.kind} on {topic}")
        ready.add(site)


def join(cfg: ExperimentConfig, site: str, node: MqttNode, seed: int, timeout: float) -> int:
    """Train as ``site`` until the server says stop; return the number of rounds served."""
    seed_everything(seed)
    if cfg.cpu_threads is not None:
        torch.set_num_threads(cfg.cpu_threads)
    device = experiment.device_for(cfg)
    data = registry.dataset(cfg.dataset, "site", sites=(site,))
    model_fn = registry.model_fn(cfg.model, data)
    clients, _ = experiment.build_clients(
        cfg, seed, list(data.sites), data, model_fn, registry.loss(data), device
    )
    client = clients[0]
    node.subscribe(f"fa/down/{site}/#")
    rounds = 0
    while True:
        _, data_bytes = node.receive(timeout)
        msg = decode(data_bytes)
        if msg.sender != "server":
            raise MessageError(f"{site}: message not from the server")
        if msg.kind == "hello":
            node.publish(f"fa/up/{site}/ready", encode(Message("ready", 0, site)))
            continue
        if msg.kind == "stop":
            return rounds
        node.publish(f"fa/up/{site}/update", encode(client.fit(msg)))
        rounds += 1
