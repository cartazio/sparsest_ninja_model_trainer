#!/usr/bin/env python3
"""Send a Pushover notification and optionally wait for acknowledgement.

Author: Carter Schonwald

Credentials come only from PUSHOVER_APP_TOKEN and PUSHOVER_USER_KEY.
They are never accepted as command-line arguments or printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


API_ROOT = "https://api.pushover.net/1"
KEY_RE = re.compile(r"^[A-Za-z0-9]{30}$")


def credential(name: str) -> str:
    value = os.environ.get(name, "")
    if not KEY_RE.fullmatch(value):
        raise SystemExit(f"{name} must be a 30-character Pushover key")
    return value


def request_json(
    url: str,
    *,
    fields: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> dict:
    data = None
    method = "GET"
    if fields is not None:
        data = urllib.parse.urlencode(fields).encode("ascii")
        method = "POST"
    request = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            payload = json.load(error)
            errors = payload.get("errors", ["Pushover rejected the request"])
        except Exception:
            errors = ["Pushover rejected the request"]
        raise SystemExit("; ".join(map(str, errors))) from None
    except urllib.error.URLError as error:
        raise SystemExit(f"Pushover network failure: {error.reason}") from None
    if payload.get("status") != 1:
        raise SystemExit("; ".join(map(str, payload.get("errors", ["Pushover failure"]))))
    return payload


def receipt_status(receipt: str, app_token: str) -> dict:
    query = urllib.parse.urlencode({"token": app_token})
    return request_json(f"{API_ROOT}/receipts/{receipt}.json?{query}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--title", default="Codex needs Carter")
    parser.add_argument("--priority", type=int, choices=(-2, -1, 0, 1, 2), default=2)
    parser.add_argument("--retry", type=int, default=60)
    parser.add_argument("--expire", type=int, default=1800)
    parser.add_argument("--wait-for-ack", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    app_token = credential("PUSHOVER_APP_TOKEN")
    user_key = credential("PUSHOVER_USER_KEY")
    if args.priority == 2:
        if args.retry < 30:
            raise SystemExit("--retry must be at least 30 seconds")
        if not 1 <= args.expire <= 10800:
            raise SystemExit("--expire must be between 1 and 10800 seconds")
    if args.poll_seconds < 5:
        raise SystemExit("--poll-seconds must be at least 5")

    if args.dry_run:
        print(json.dumps({"status": "validated", "network": False}))
        return

    fields = {
        "token": app_token,
        "user": user_key,
        "message": args.message,
        "title": args.title,
        "priority": str(args.priority),
    }
    if args.priority == 2:
        fields["retry"] = str(args.retry)
        fields["expire"] = str(args.expire)

    sent = request_json(f"{API_ROOT}/messages.json", fields=fields)
    receipt = sent.get("receipt")
    print(json.dumps({"status": "sent", "receipt": receipt}))

    if not args.wait_for_ack:
        return
    if not receipt:
        raise SystemExit("--wait-for-ack requires an emergency-priority receipt")

    while True:
        state = receipt_status(receipt, app_token)
        if state.get("acknowledged") == 1:
            print(
                json.dumps(
                    {
                        "status": "acknowledged",
                        "acknowledged_at": state.get("acknowledged_at"),
                        "device": state.get("acknowledged_by_device"),
                    }
                )
            )
            return
        if state.get("expired") == 1:
            print(json.dumps({"status": "expired"}))
            raise SystemExit(2)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
