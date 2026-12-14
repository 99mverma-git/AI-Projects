"""
=========================================================
TERMINAL CHAT - the fastest way to try the agent
=========================================================

Run:   python -m app.cli               (customer C1001)
       python -m app.cli --customer C1002

Type your message. When a ticket needs approval you will be
asked "y/n". Type "exit" to quit.

Try these with C1001 (bill jumped, lives in Noida where
there is an active outage):
    Why is my bill so high this month?
    No internet since morning
    How long do refunds take for a billing dispute?
    Please raise a complaint about the caller tune charge
=========================================================
"""

import argparse
import uuid

from app.service import build_default_service


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer", default="C1001", help="C1001, C1002 or C1003")
    args = parser.parse_args()

    service = build_default_service()
    session = f"cli-{uuid.uuid4().hex[:8]}"      # new conversation each run
    print(f"TelcoOne support - customer {args.customer} (type 'exit' to quit)\n")

    while True:
        text = input("You: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue

        reply = service.chat(args.customer, session, text)
        while reply["status"] == "awaiting_approval":
            t = reply["ticket"]
            print(f"\nBot [{reply['route']}]: {reply['answer']}")
            print(f"   category={t['category']} priority={t['priority']}\n   summary: {t['summary']}")
            ok = input("Approve? (y/n): ").strip().lower() == "y"
            reply = service.approve(args.customer, session, ok)

        sources = f"   (sources: {', '.join(reply['sources'])})" if reply["sources"] else ""
        print(f"\nBot [{reply['route']}]: {reply['answer']}{sources}\n")


if __name__ == "__main__":
    main()
