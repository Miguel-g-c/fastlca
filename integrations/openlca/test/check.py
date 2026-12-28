"""Compares surefire reports and the sparse check with the expected list. Started by
in_container.sh.

usage: check.py ARCH EXPECTED SUITE=REPORTS_DIR... sparse=SPARSE_LOG

Exit 0 when, for each suite, the number of tests run is the expected total, every failed
test is listed as expected for ARCH (arm64 or x64) with a message that starts as listed,
every class listed as "pass" passed exactly its count, and the last result line of the
sparse check says OK. The last line printed is the summary.
"""
import glob
import os
import sys
import xml.etree.ElementTree as ET


def read_expected(path, arch, suites):
    """({(suite, test): message prefix} of the failures expected on arch,
    {(suite, class): n}, {suite: total})"""
    fails, passes, totals = {}, {}, {}
    for number, line in enumerate(open(path), 1):
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        where = f"{path}:{number}"
        if words[0] not in suites:
            sys.exit(f"{where}: unknown suite {words[0]} (known: {', '.join(suites)})")
        if len(words) >= 5 and words[1] == "fail":
            suite, _, test, arch_of = words[:4]
            if arch_of not in ("any", "arm64", "x64"):
                sys.exit(f"{where}: arch is any, arm64 or x64, not {arch_of}")
            if arch_of in ("any", arch):
                fails[suite, test] = line.split(None, 4)[4].strip()
        elif len(words) == 4 and words[1] == "pass":
            passes[words[0], words[2]] = int(words[3])
        elif len(words) == 3 and words[1] == "total":
            totals[words[0]] = int(words[2])
        else:
            sys.exit(f"{where}: not an entry: {line.strip()}")
    missing = [s for s in suites if s not in totals]
    if missing:
        sys.exit(f"{path}: no total for {', '.join(missing)}")
    return fails, passes, totals


def read_reports(directory):
    """[(class, method, status, message)], status pass, fail or skip"""
    cases = []
    for path in sorted(glob.glob(os.path.join(directory, "TEST-*.xml"))):
        for case in ET.parse(path).getroot().iter("testcase"):
            status, message = "pass", ""
            for child in case:
                if child.tag in ("failure", "error"):
                    status = "fail"
                    text = child.get("message") or child.get("type") or ""
                    message = text.splitlines()[0] if text else ""
                elif child.tag == "skipped" and status == "pass":
                    status = "skip"
            cases.append((case.get("classname"), case.get("name"), status, message))
    return cases


def sparse_result(path):
    """the text of the last "sparse result:" line of the sparse check, or None"""
    lines = [l.strip() for l in open(path)] if os.path.exists(path) else []
    results = [l[len("sparse result: "):] for l in lines if l.startswith("sparse result: ")]
    return results[-1] if results else None


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    arch, expected = sys.argv[1], sys.argv[2]
    dirs = dict(item.split("=", 1) for item in sys.argv[3:])
    sparse_log = dirs.pop("sparse", None)
    fails, passes, totals = read_expected(expected, arch, list(dirs))

    problems, counts, ran = [], [], {}
    for suite, directory in dirs.items():
        cases = read_reports(directory)
        statuses = [status for _, _, status, _ in cases]
        if len(cases) != totals[suite]:
            problems.append(f"{suite}: {len(cases)} tests in the reports of {directory}, "
                            f"expected {totals[suite]}")
        unexpected = 0
        for cls, method, status, message in cases:
            test = f"{cls}.{method}"
            ran[suite, test] = status
            if status != "fail":
                continue
            if (suite, test) not in fails:
                unexpected += 1
                problems.append(f"unexpected failure: {suite} {test}: {message}")
            elif not message.startswith(fails[suite, test]):
                unexpected += 1
                problems.append(f"failure with another message: {suite} {test}: {message} "
                                f"(expected: {fails[suite, test]})")
            else:
                print(f"expected failure: {suite} {test}: {message}")
        for cls in sorted(cls for (s, cls) in passes if s == suite):
            mine = [status for c, _, status, _ in cases if c == cls]
            if mine.count("pass") != passes[suite, cls]:
                problems.append(f"must pass {passes[suite, cls]}: {suite} {cls}: {len(mine)} run, "
                                f"{mine.count('pass')} passed, {mine.count('skip')} skipped, "
                                f"{mine.count('fail')} failed")
        failed = statuses.count("fail")
        counts.append(f"{suite} {len(cases)} run, {statuses.count('pass')} passed, "
                      f"{statuses.count('skip')} skipped, {failed} failed "
                      f"({failed - unexpected} expected, {unexpected} not)")

    for (suite, test), prefix in sorted(fails.items()):
        status = ran.get((suite, test), "not run")
        if status != "fail":
            print(f"note: expected to fail but {status}: {suite} {test} ({prefix})")

    if sparse_log is not None:
        result = sparse_result(sparse_log)
        if result is None:
            problems.append(f"sparse: no result line in {sparse_log}")
            counts.append("sparse not run")
        else:
            if not result.endswith(": OK"):
                problems.append(f"sparse: {result}")
            counts.append(f"sparse {result.rsplit(': ', 1)[0]}")

    for problem in problems:
        print(problem)
    verdict = "OK" if not problems else f"FAILED, problems above: {len(problems)}"
    print(f"summary: {'; '.join(counts)}: {verdict}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
