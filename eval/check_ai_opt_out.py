"""
Check that the AWS account is opted out of AI service data use for Rekognition.

AWS AI services, Rekognition included, may store and use the images you send
them to improve the service unless the account is opted out. The opt-out is an
account-level setting (an AI services opt-out policy in AWS Organizations), not
a parameter on the Rekognition API call, so `face_similarity.py` cannot set it.
Run this before scoring.

Usage:
    python check_ai_opt_out.py            # uses the default AWS credentials
    python check_ai_opt_out.py --profile research

Exit codes:
    0  Rekognition is opted out
    1  No opt-out applies to Rekognition (turn it on before scoring)
    2  The check could not be completed (see the message)

Needs `organizations:DescribeEffectivePolicy`. To turn the opt-out on, see
https://docs.aws.amazon.com/accounts/latest/reference/opt-out-ai-data-use.html
"""

from __future__ import annotations

import argparse
import json
import sys

import boto3
from botocore.exceptions import BotoCoreError, ClientError

POLICY_TYPE = "AISERVICES_OPT_OUT_POLICY"
HOWTO = "https://docs.aws.amazon.com/accounts/latest/reference/opt-out-ai-data-use.html"


def rekognition_setting(policy: dict) -> str | None:
    """Return the opt-out value that applies to Rekognition, or None if unset.

    A service-specific entry wins over the `default` entry, as in AWS's own
    evaluation of the policy."""
    services = policy.get("services", {})
    for key in ("rekognition", "default"):
        value = services.get(key, {}).get("opt_out_policy")
        # Effective policies normally carry the plain value; accept the
        # "@@assign" form of a written policy as well.
        if isinstance(value, dict):
            value = value.get("@@assign")
        if value:
            return value
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default=None, help="AWS profile name (default: standard credential chain)")
    args = p.parse_args(argv)

    try:
        session = boto3.Session(profile_name=args.profile)
        org = session.client("organizations")
        resp = org.describe_effective_policy(PolicyType=POLICY_TYPE)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code == "EffectivePolicyNotFoundException":
            print(f"NOT OPTED OUT: no AI services opt-out policy applies to this account.\nTurn it on: {HOWTO}")
            return 1
        if code == "AWSOrganizationsNotInUseException":
            print(f"NOT OPTED OUT: this account has no AWS organization, so no opt-out policy can apply.\nTurn it on: {HOWTO}")
            return 1
        print(f"UNKNOWN: could not read the opt-out policy ({code or e}).", file=sys.stderr)
        return 2
    except BotoCoreError as e:
        print(f"UNKNOWN: could not reach AWS ({e}).", file=sys.stderr)
        return 2

    try:
        policy = json.loads(resp["EffectivePolicy"]["PolicyContent"])
    except (KeyError, TypeError, ValueError) as e:
        print(f"UNKNOWN: unexpected policy response ({e}).", file=sys.stderr)
        return 2

    setting = rekognition_setting(policy)
    if setting == "optOut":
        print("OK: Rekognition is opted out of AI service data use.")
        return 0
    print(f"NOT OPTED OUT: the policy sets Rekognition to {setting or 'nothing'}.\nTurn it on: {HOWTO}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
