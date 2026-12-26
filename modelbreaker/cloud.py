"""Who can really read or replace your model files in the cloud?

Uses the aws, gcloud or az program and the login you already have. Every command it can send is in READ below, and all of them only read.
It never opens, copies or changes a model file.
"""
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .project import CODE, SKIP

READ = {
    "aws": {("sts", "get-caller-identity"), ("iam", "list-roles"), ("iam", "list-users"), ("iam", "simulate-principal-policy"),
            *(("s3api", x) for x in ("get-public-access-block", "get-bucket-policy", "get-bucket-policy-status", "get-bucket-acl", "get-bucket-versioning",
                                     "get-bucket-ownership-controls", "get-object-lock-configuration", "get-bucket-logging", "list-objects-v2"))},
    "gcloud": {("storage", "buckets", "describe"), ("storage", "buckets", "get-iam-policy"), ("projects", "get-iam-policy")},
    "az": {("storage", "account", "show"), ("storage", "account", "blob-service-properties", "show"), ("storage", "container-rm", "show"), ("role", "assignment", "list")},
}
READS, WRITES = "s3:GetObject", ("s3:PutObject", "s3:DeleteObject")
MISSING = ("NoSuchPublicAccessBlockConfiguration", "NoSuchBucketPolicy", "ObjectLockConfigurationNotFoundError", "OwnershipControlsNotFoundError")


class Refused(Exception):
    pass


def look(tool, *words, flags=()):
    """Run one read-only command and return its JSON."""
    if words not in READ[tool]:
        raise ValueError(f"not a read-only command: {words}")
    exe = shutil.which(tool)
    if not exe:
        raise Refused(f"the {tool} program is not installed")
    env = {**os.environ, "AWS_PAGER": "", "CLOUDSDK_CORE_DISABLE_PROMPTS": "1", "AZURE_CORE_ONLY_SHOW_ERRORS": "1", "AZURE_EXTENSION_USE_DYNAMIC_INSTALL": "no"}
    out = {"aws": ["--output", "json"], "gcloud": ["--format=json"], "az": ["--output", "json"]}[tool]
    try:
        r = subprocess.run([exe, *words, *flags, *out], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, env=env)
    except subprocess.TimeoutExpired:
        raise Refused("no answer in two minutes")
    if r.returncode:
        if any(x in r.stderr for x in MISSING):
            return None
        why = [x for x in r.stderr.strip().splitlines() if x.strip()] or ["failed"]
        raise Refused(re.sub(r"\S*(token|secret|key)\S*[=:]\s*\S+", "…", why[-1], flags=re.I)[:200])
    return json.loads(r.stdout) if r.stdout.strip() else {}


def part(rep, what, f, lost):
    """One check. A refusal is written down, never counted as a pass."""
    try:
        out = f()
        rep.done.append("Cloud: " + what)
        return out
    except Refused as e:
        lost.append(what)
        rep.skip(f"Cloud, {what}: {e}")
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        lost.append(what)
        rep.skip(f"Cloud, {what}: unexpected answer ({type(e).__name__})")


def listed(names, n=12):
    names = sorted(names)
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def as_list(x):
    return x if isinstance(x, list) else [x] if x is not None else []


def anyone(p):
    return p == "*" or isinstance(p, dict) and "*" in as_list(p.get("AWS"))


def outside(doc, account):
    """Accounts other than yours, and 'anyone', that a policy lets in."""
    out = set()
    for s in as_list((doc or {}).get("Statement")):
        if s.get("Effect") != "Allow":
            continue
        p = s.get("Principal")
        if anyone(p) and not s.get("Condition"):
            out.add("anyone")
        for a in as_list(p.get("AWS")) if isinstance(p, dict) else []:
            if (m := re.search(r"\b(\d{12})\b", str(a))) and m[1] != account:
                out.add("account " + m[1])
    return out


def aws(rep, bucket, prefix, limit=300):
    where, on, lost = "s3://" + bucket, ("--bucket", bucket), []
    s3 = lambda what, *more: look("aws", "s3api", what, flags=[*on, *more])
    live = {}
    me = part(rep, "your AWS login", lambda: look("aws", "sts", "get-caller-identity"), lost)
    if not me:
        return live
    account = me["Account"]

    def public():
        b = (s3("get-public-access-block") or {}).get("PublicAccessBlockConfiguration", {})
        off = [k for k in ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets") if not b.get(k)]
        live["block public access"] = not off
        if off:
            rep.add("medium", "The bucket does not block public access itself", "Off: " + ", ".join(off) + ". An account-wide block may still apply.", where)

    def policy():
        raw = s3("get-bucket-policy")
        doc = json.loads(raw["Policy"]) if raw else {}
        status = (s3("get-bucket-policy-status") or {}).get("PolicyStatus", {}) if raw else {}
        who = outside(doc, account)
        if status.get("IsPublic") or "anyone" in who:
            blocked = live.get("block public access")
            rep.add("medium" if blocked else "critical", "The bucket policy lets anyone in" if blocked else "Anyone can use this bucket", "The bucket policy is public." + (" Only the public access block stops it." if blocked else ""), where)
        if other := who - {"anyone"}:
            rep.add("medium", "Another account has access through the bucket policy", listed(other), where)
        return raw and raw["Policy"]

    def acl():
        open_ = {(g["Grantee"].get("URI", "").rsplit("/", 1)[-1], g["Permission"]) for g in s3("get-bucket-acl")["Grants"]} & {(a, b) for a in ("AllUsers", "AuthenticatedUsers") for b in ("READ", "WRITE", "WRITE_ACP", "READ_ACP", "FULL_CONTROL")}
        if open_:
            rep.add("medium" if live.get("block public access") else "critical", "The bucket's access list includes strangers", ", ".join(sorted(f"{a}: {b}" for a, b in open_)), where)

    def history():
        live["versioning"] = (s3("get-bucket-versioning") or {}).get("Status") == "Enabled"
        if not live["versioning"]:
            rep.add("medium", "A replaced model file cannot be restored", "Versioning is off, so an overwrite removes the good copy.", where)
        lock = s3("get-object-lock-configuration")
        if not (lock or {}).get("ObjectLockConfiguration", {}).get("Rule"):
            rep.add("low", "Model files are not locked against change", "Object Lock has no default rule.", where)

    def logs():
        if not (s3("get-bucket-logging") or {}).get("LoggingEnabled"):
            rep.add("low", "No access log on the bucket", "Server access logging is off. CloudTrail data events may still record downloads; this was not checked.", where)
    part(rep, "public access block", public, lost)
    doc = part(rep, "bucket policy", policy, lost)
    part(rep, "access list", acl, lost)
    part(rep, "versioning and lock", history, lost)
    part(rep, "access log", logs, lost)

    def people():
        roles, users = look("aws", "iam", "list-roles")["Roles"], look("aws", "iam", "list-users")["Users"]
        key = prefix.rstrip("/") + "/model" if prefix.endswith("/") or not prefix else prefix
        todo = [r for r in roles if "/aws-service-role/" not in r["Arn"]] + users
        if len(todo) > limit:
            rep.skip(f"Cloud: only the first {limit} of {len(todo)} users and roles were checked")
        arn = me["Arn"].replace(":sts::", ":iam::")

        def can(p):
            try:
                got = look("aws", "iam", "simulate-principal-policy", flags=["--policy-source-arn", p["Arn"], "--action-names", READS, *WRITES, "--resource-arns", f"arn:aws:s3:::{bucket}/{key.lstrip('/')}"])
                return p, {e["EvalActionName"] for e in got["EvaluationResults"] if e["EvalDecision"] == "allowed"}, None
            except Refused as e:
                return p, set(), str(e)
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(can, todo[:limit]))
        failed = [e for _, _, e in got if e]
        if failed and len(failed) == len(got):
            raise Refused(failed[0])
        if failed:
            rep.skip(f"Cloud: {len(failed)} of {len(got)} users and roles could not be checked: {failed[0]}")
        read = {p["Arn"].split(":")[-1] for p, a, _ in got if READS in a}
        write = {p["Arn"].split(":")[-1] for p, a, _ in got if a & set(WRITES)}
        rep.add("info", "Who can read the model files", f"{len(read)} of {len(got)} users and roles: {listed(read) or 'none'}", where)
        rep.add("low" if len(write) > 3 else "info", "Who can replace or delete the model files", f"{len(write)} of {len(got)} users and roles: {listed(write) or 'none'}", where)
        for p, a, _ in got:
            trust = outside(p.get("AssumeRolePolicyDocument"), account)
            if a and trust:
                verb = "replace" if a & set(WRITES) else "read"
                rep.add("critical" if "anyone" in trust else "high" if verb == "replace" else "medium", f"Someone outside your account can take a role that can {verb} the model files",
                        f"{p['Arn'].split(':')[-1]} trusts {listed(trust)}", where)
        mine = next((a for p, a, _ in got if p["Arn"] == arn), None)
        if mine and mine & set(WRITES):
            rep.add("info", "Your own login can replace the model files", "Use a read-only login for servers and for tests like this.", where)
        rep.skip("Cloud: the IAM simulator does not apply grants in the bucket policy, organisation rules or conditions, so real access can differ")
    part(rep, "users and roles", people, lost)
    return live


def gcp(rep, bucket, prefix):
    where, lost, live = "gs://" + bucket, [], {}
    info = part(rep, "bucket settings", lambda: look("gcloud", "storage", "buckets", "describe", flags=[where, "--raw"]), lost)
    if info:
        iam = info.get("iamConfiguration", {})
        live["block public access"] = iam.get("publicAccessPrevention") == "enforced"
        live["versioning"] = bool(info.get("versioning", {}).get("enabled"))
        if not live["block public access"]:
            rep.add("medium", "The bucket does not block public access itself", "Public access prevention is not enforced here. An organisation rule may still apply.", where)
        if not iam.get("uniformBucketLevelAccess", {}).get("enabled"):
            rep.add("medium", "Single files can have their own access list", "Uniform bucket-level access is off, so a file can be public even if the bucket is not.", where)
        soft = int(info.get("softDeletePolicy", {}).get("retentionDurationSeconds") or 0)
        if not live["versioning"] and not soft:
            rep.add("medium", "A replaced model file cannot be restored", "Versioning and soft delete are both off.", where)
        if not info.get("logging"):
            rep.add("low", "No access log on the bucket", "Usage logging is off. Cloud Audit Logs may still record downloads; this was not checked.", where)
    can_read = re.compile(r"^roles/(storage\.(admin|object(Admin|Viewer|User)|legacyObject(Reader|Owner))|owner)$")
    can_write = re.compile(r"^roles/(storage\.(admin|object(Admin|User|Creator)|legacyBucket(Writer|Owner))|owner)$")

    def members(doc, place):
        read, write, other = set(), set(), set()
        for b in doc.get("bindings", []):
            who = set(b.get("members", []))
            r, w = bool(can_read.match(b["role"])), bool(can_write.match(b["role"]))
            read |= who if r else set()
            write |= who if w else set()
            if not b["role"].startswith("roles/"):
                other.add(b["role"].rsplit("/", 1)[-1])
            if who & {"allUsers", "allAuthenticatedUsers"} and (r or w or b["role"].startswith("roles/storage.")):
                rep.add("critical", "Anyone can use this bucket", f"{b['role']} is granted to {listed(who & {'allUsers', 'allAuthenticatedUsers'})}", where)
        rep.add("info", f"Who can read the model files, from the {place}", listed(read) or "no one listed", where)
        rep.add("low" if len(write) > 3 else "info", f"Who can replace or delete the model files, from the {place}", listed(write) or "no one listed", where)
        if other:
            rep.skip(f"Cloud: custom roles on the {place} were not opened: {listed(other)}")
    part(rep, "bucket permissions", lambda: members(look("gcloud", "storage", "buckets", "get-iam-policy", flags=[where]), "bucket"), lost)
    if info and info.get("projectNumber"):
        part(rep, "project permissions", lambda: members(look("gcloud", "projects", "get-iam-policy", flags=[str(info["projectNumber"])]), "project"), lost)
    rep.skip("Cloud: permissions from a folder or organisation above the project were not checked")
    return live


def azure(rep, account, container):
    where, lost, live = f"az://{account}/{container}", [], {}
    info = part(rep, "storage account settings", lambda: look("az", "storage", "account", "show", flags=["--name", account]), lost)
    if not info:
        return live
    group = ("--account-name", account, "--resource-group", info["resourceGroup"])
    live["block public access"] = info.get("allowBlobPublicAccess") is False
    if not live["block public access"]:
        rep.add("medium", "The storage account allows public containers", "allowBlobPublicAccess is not off.", where)
    if info.get("allowSharedKeyAccess") is not False:
        rep.add("medium", "One shared key opens the whole storage account", "Shared key access is on. Anyone holding the key can read and replace everything, and it does not show who did it.", where)
    if (info.get("networkRuleSet") or info.get("networkAcls") or {}).get("defaultAction") == "Allow" and info.get("publicNetworkAccess") != "Disabled":
        rep.add("low", "The storage account answers every network", "The network rule allows all by default.", where)

    def box():
        c = look("az", "storage", "container-rm", "show", flags=["--name", container, "--storage-account", account, "--resource-group", info["resourceGroup"]])
        if str(c.get("publicAccess") or "None").lower() != "none":
            rep.add("critical" if info.get("allowBlobPublicAccess") is not False else "medium", "Anyone can read this container", f"Public access is {c['publicAccess']}.", where)

    def history():
        s = look("az", "storage", "account", "blob-service-properties", "show", flags=group)
        live["versioning"] = bool(s.get("isVersioningEnabled"))
        if not live["versioning"] and not (s.get("deleteRetentionPolicy") or {}).get("enabled"):
            rep.add("medium", "A replaced model file cannot be restored", "Versioning and soft delete are both off.", where)

    def people():
        scope = f"{info['id']}/blobServices/default/containers/{container}"
        rows = look("az", "role", "assignment", "list", flags=["--scope", scope, "--include-inherited", "--include-groups"])
        keys = "" if info.get("allowSharedKeyAccess") is False else "|Owner|Contributor|Storage Account (Contributor|Key Operator Service Role)"
        w = re.compile(rf"^(Storage Blob Data (Owner|Contributor){keys})$")
        who = lambda ok: {f"{x.get('principalName') or x.get('principalId')} ({x['roleDefinitionName']})" for x in rows if ok(x["roleDefinitionName"])}
        write, read = who(w.match), who(lambda r: w.match(r) or r in ("Storage Blob Data Reader", "Reader and Data Access"))
        rep.add("info", "Who can read the model files", listed(read) or "no one listed", where)
        rep.add("low" if len(write) > 3 else "info", "Who can replace or delete the model files", listed(write) or "no one listed", where)
    if container:
        part(rep, "container access", box, lost)
        part(rep, "role assignments", people, lost)
    part(rep, "versioning and soft delete", history, lost)
    rep.skip("Cloud: shared access links that were already handed out cannot be listed, and custom roles were not opened")
    return live


def parse(url):
    """('aws' | 'gcp' | 'azure', bucket or account, prefix or container)"""
    if m := re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])(?:/([^\s]*))?", url):
        return "aws", m[1], m[2] or ""
    if m := re.fullmatch(r"gs://([a-z0-9][a-z0-9._-]{1,220}[a-z0-9])(?:/([^\s]*))?", url):
        return "gcp", m[1], m[2] or ""
    if m := re.fullmatch(r"(?:az://([a-z0-9]{3,24})|https://([a-z0-9]{3,24})\.blob\.core\.windows\.net)(?:/([a-z0-9$][a-z0-9-]{2,62}))?(?:/\S*)?", url):
        return "azure", m[1] or m[2], m[3] or ""
    raise ValueError("give s3://bucket/path, gs://bucket/path or az://account/container")


CLAIMS = {"block public access": r"(?is)(block_public_acls\s*=\s*true|BlockPublicAcls\"?\s*[:=]\s*\"?true|public_access_prevention\s*=\s*\"enforced\"|allow_(nested_items_to_be_public|blob_public_access)\s*=\s*false)",
          "versioning": r"(?is)(versioning(_configuration)?\"?\s*[:=]?\s*\{[^}]*(enabled\s*=\s*true|status\"?\s*[:=]\s*\"?Enabled)|versioning_enabled\s*=\s*true)"}


def drift(rep, live, folder, bucket):
    """Do the files that mention this bucket promise something the live account does not do?"""
    n = 0
    for p in sorted(Path(folder).rglob("*")):
        if SKIP & set(p.parts) or p.is_symlink() or not p.is_file() or p.suffix.lower() not in CODE or p.stat().st_size > 2 << 20:
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        if not re.search(rf"(?<![\w.-]){re.escape(bucket)}(?![\w-])", src):
            continue
        n += 1
        for what, pattern in CLAIMS.items():
            if live.get(what) is False and re.search(pattern, src):
                rep.add("high", "The live account is weaker than your files say", f"Your file turns on {what}, but it is off in the cloud.", str(p))
    rep.done.append(f"Cloud: compared with {n} project files that name {bucket}")


def scan(rep, url, folder=None):
    kind, box, inner = parse(url)
    live = {"aws": aws, "gcp": gcp, "azure": azure}[kind](rep, box, inner)
    if folder:
        drift(rep, live or {}, folder, box)
