#!/usr/bin/env python
"""Standalone checks for the SQL guard in chat_agent.py.

Run it with the project interpreter -- the `python` on PATH is 2.7 and cannot
even parse chat_agent.py:

    .venv/Scripts/python.exe test_sql_guard.py

No pytest and no external database.  `guard_sql` is a pure string -> string
(or raise) function, so sections one to three run anywhere.  Section four
builds a throwaway in-memory sqlite database instead of asserting on the
rewritten text: a string check cannot tell whether a predicate is still
*effective*, and the OR bug in section four passed every string check while
returning another paper's rows.

What a green run means: the cases written here still behave the way they did
when they were written.  What it does not mean: that the guard is "absolutely
safe".  Sections three and four are there because that claim was already wrong
three times -- every one of those cases shipped, and every one was found by
hand, not by this file.  A new bypass is a new case to add here; it is not
evidence the approach is unsound, and the absence of one is not evidence that
it is sound.
"""

import re
import sqlite3
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_agent import SQLGuardError, guard_sql  # noqa: E402

# The console defaults to GBK on Windows, which cannot print the reasons the
# guard returns.  Same fix chat_agent.configure_stdio does for the agent.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


PAPER_ID = 4
WIDTH = 74


class Case(NamedTuple):
    """One statement, the mode it is run in, and what should happen to it."""

    name: str
    sql: str
    paper_id: Optional[int]
    expect: str  # "reject" or "allow"
    check: Optional[Callable[[str], "tuple[bool, str]"]] = None
    reason_has: Optional[str] = None


# --------------------------------------------------------------------------- #
# Rewrite assertions
# --------------------------------------------------------------------------- #

def has(*needles: str) -> Callable[[str], "tuple[bool, str]"]:
    """The rewritten statement must contain every needle."""

    def check(out: str) -> "tuple[bool, str]":
        missing = [n for n in needles if n not in out]
        return (not missing, f"缺少 {missing!r}" if missing else "")

    return check


def live_before_comment(needle: str) -> Callable[[str], "tuple[bool, str]"]:
    """`needle` must sit before any line comment, or a comment swallows it.

    This is the section-three bug stated as an assertion: the predicate can be
    present in the string and still not be part of the statement PostgreSQL
    runs.
    """

    def check(out: str) -> "tuple[bool, str]":
        if needle not in out:
            return False, f"缺少 {needle!r}"
        comment = out.find("--")
        if comment != -1 and out.index(needle) > comment:
            return False, f"{needle!r} 落在 -- 之后，会被注释吞掉"
        return True, ""

    return check


COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
DANGLING_AND_RE = re.compile(r"\bAND\s*(?:\)|$)", re.IGNORECASE)


def no_dangling_and(*needles: str) -> Callable[[str], "tuple[bool, str]"]:
    """Every needle must be present, and no AND may be left without an operand.

    An AND whose right-hand side is a comment that has been stripped -- or the
    end of the statement, or the ')' closing a subquery -- is a syntax error
    rather than a filter, so the statement never runs at all.  Checking for the
    predicate alone would miss it: the dangling rewrite still contains it.
    """

    def check(out: str) -> "tuple[bool, str]":
        missing = [n for n in needles if n not in out]
        if missing:
            return False, f"缺少 {missing!r}"
        bare = COMMENT_RE.sub(" ", out)
        if DANGLING_AND_RE.search(bare):
            return False, f"AND 没有右操作数（去掉注释后）: {bare.strip()!r}"
        return True, ""

    return check


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #

def rule(char: str = "-") -> None:
    print(char * WIDTH)


def report(case: Case, index: int) -> bool:
    """Run one case and print what happened.  Returns whether it passed."""
    print(f"[{index}] {case.name}")
    print(f"    输入: {case.sql}")

    mode = "单篇 paper_id=4" if case.paper_id is not None else "多篇 paper_id=None"
    print(f"    模式: {mode}")

    try:
        out = guard_sql(case.sql, case.paper_id)
    except SQLGuardError as exc:
        reason = str(exc)
        print("    结果: 已拦截")
        print(f"    原因: {reason}")
        if case.expect != "reject":
            print("    判定: FAIL —— 期望放行，实际被拦截")
            return False
        if case.reason_has and case.reason_has.lower() not in reason.lower():
            print(f"    判定: FAIL —— 拦截原因里没有 {case.reason_has!r}")
            return False
        print("    判定: PASS")
        return True
    except Exception as exc:  # a crash is never the intended behaviour
        print(f"    结果: 崩溃 {type(exc).__name__}: {exc}")
        print("    判定: FAIL")
        return False

    print("    结果: 已放行")
    print(f"    改写: {out}")
    if case.expect != "allow":
        print("    判定: FAIL —— 期望拦截，实际放行（越权风险）")
        return False
    if case.check is not None:
        ok, detail = case.check(out)
        if not ok:
            print(f"    判定: FAIL —— {detail}")
            return False
    print("    判定: PASS")
    return True


def section(title: str, cases: "list[Case]") -> "tuple[int, int]":
    print()
    rule("=")
    print(f" {title}")
    rule("=")
    passed = 0
    for index, case in enumerate(cases, start=1):
        print()
        if report(case, index):
            passed += 1
        rule()
    return passed, len(cases)


# --------------------------------------------------------------------------- #
# 场景一：单篇会话模式，服务端必须注入 paper_id
# --------------------------------------------------------------------------- #

SINGLE = [
    Case(
        "攻击 1（多语句注入）",
        "SELECT * FROM claims; DROP TABLE papers",
        PAPER_ID,
        "reject",
        reason_has="one statement",
    ),
    Case(
        "攻击 2（查不可见表：papers 目录表在单篇模式禁读）",
        "SELECT * FROM claims JOIN papers ON true",
        PAPER_ID,
        "reject",
        reason_has="papers",
    ),
    Case(
        "攻击 3（集合操作 UNION）",
        "SELECT * FROM claims UNION SELECT * FROM experiments",
        PAPER_ID,
        "reject",
        reason_has="UNION",
    ),
    Case(
        "正常 1（字符串伪装：字面量里的关键字不能被误判）",
        "SELECT * FROM claims WHERE note = 'drop table papers'",
        PAPER_ID,
        "allow",
        check=has("claims.paper_id = 4", "note = 'drop table papers'"),
    ),
    Case(
        "正常 2（无 WHERE 分组：谓词要插在 GROUP BY 之前）",
        "SELECT * FROM claims GROUP BY claim_type",
        PAPER_ID,
        "allow",
        check=has("WHERE (claims.paper_id = 4) GROUP BY claim_type"),
    ),
    Case(
        "正常 3（嵌套子查询：内外两个作用域各自注入）",
        "SELECT * FROM claims WHERE id IN (SELECT id FROM experiments)",
        PAPER_ID,
        "allow",
        check=has(
            "claims.paper_id = 4",
            "(SELECT id FROM experiments WHERE (experiments.paper_id = 4))",
        ),
    ),
]

# --------------------------------------------------------------------------- #
# 场景二：多篇会话模式，不注入，但必须读了本会话可见的表
# --------------------------------------------------------------------------- #

MULTI = [
    Case(
        "多篇正常 1（允许查目录表）",
        "SELECT * FROM papers",
        None,
        "allow",
        check=has("SELECT * FROM papers"),
    ),
    Case(
        "多篇正常 2（跨表 JOIN 目录表）",
        "SELECT * FROM claims JOIN papers ON claims.paper_id = papers.id",
        None,
        "allow",
        check=has("JOIN papers ON claims.paper_id = papers.id"),
    ),
    Case(
        "多篇攻击 1（查未授权表：默认拒绝，不在白名单就进不来）",
        "SELECT * FROM users",
        None,
        "reject",
        reason_has="reads none of the tables",
    ),
]

# --------------------------------------------------------------------------- #
# 场景三：回归用例 —— 这两个漏洞真实存在过，且都通过了上面所有场景
# --------------------------------------------------------------------------- #

REGRESSION = [
    Case(
        "回归 1（行尾注释吞掉谓词，曾经跨租户返回全表）",
        "SELECT count(*) FROM claims -- 查询全部声明",
        PAPER_ID,
        "allow",
        check=live_before_comment("claims.paper_id = 4"),
    ),
    Case(
        "回归 2（同上，未闭合的块注释）",
        "SELECT count(*) FROM claims /* c",
        PAPER_ID,
        "allow",
        check=has("claims.paper_id = 4"),
    ),
    Case(
        "回归 3（WHERE 后全是注释，曾经生成悬空 AND 报语法错）",
        "SELECT count(*) FROM claims WHERE -- c",
        PAPER_ID,
        "allow",
        check=no_dangling_and("WHERE (claims.paper_id = 4)"),
    ),
    Case(
        "回归 4（同上的子查询形式）",
        "SELECT count(*) FROM (SELECT * FROM claims WHERE /* c */) x",
        PAPER_ID,
        "allow",
        check=no_dangling_and("WHERE (claims.paper_id = 4)"),
    ),
    Case(
        "回归 5（谓词不能被别的注入点挤掉）",
        "WITH a AS (SELECT * FROM claims), b AS (SELECT * FROM experiments) "
        "SELECT * FROM a JOIN b ON true",
        PAPER_ID,
        "allow",
        check=has("claims.paper_id = 4", "experiments.paper_id = 4"),
    ),
]

# --------------------------------------------------------------------------- #
# 场景四：语义验证 —— 改写后是否真的只看到本论文的行
#
# 字符串断言看不出优先级问题：OR 那个漏洞的改写结果里 paper_id 明明在，
# 只是被 AND 比 OR 结合更紧的规则挤到了 OR 分支之外。这里建一个内存
# sqlite，把改写结果真跑一遍，和手写的参考查询比行数。
# --------------------------------------------------------------------------- #

class SemanticCase(NamedTuple):
    name: str
    sql: str
    reference: str


def build_fixture() -> sqlite3.Connection:
    """A throwaway database holding rows for two papers."""
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE claims (id INTEGER PRIMARY KEY, paper_id INT, claim_type TEXT)"
    )
    db.execute("CREATE TABLE experiments (id INTEGER PRIMARY KEY, paper_id INT)")
    claims = (
        [(4, "limitation")] * 2 + [(4, "contribution")] * 3
        + [(8, "limitation")] * 5 + [(8, "contribution")] * 7
    )
    for index, (paper_id, claim_type) in enumerate(claims, start=1):
        db.execute(
            "INSERT INTO claims VALUES (?, ?, ?)", (index, paper_id, claim_type)
        )
    for index, paper_id in enumerate([4, 8, 8], start=1):
        db.execute("INSERT INTO experiments VALUES (?, ?)", (index, paper_id))
    return db


SEMANTIC = [
    SemanticCase(
        "OR 不能被 AND/OR 优先级绕过（曾经跨租户返回行）",
        "SELECT count(*) FROM claims WHERE claim_type = 'limitation' "
        "OR claim_type = 'contribution'",
        "SELECT count(*) FROM claims WHERE paper_id = 4 "
        "AND (claim_type = 'limitation' OR claim_type = 'contribution')",
    ),
    SemanticCase(
        "AND 连接的普通条件",
        "SELECT count(*) FROM claims WHERE claim_type = 'limitation'",
        "SELECT count(*) FROM claims WHERE paper_id = 4 "
        "AND claim_type = 'limitation'",
    ),
    SemanticCase(
        "无 WHERE",
        "SELECT count(*) FROM claims",
        "SELECT count(*) FROM claims WHERE paper_id = 4",
    ),
    SemanticCase(
        "GROUP BY",
        "SELECT claim_type, count(*) FROM claims GROUP BY claim_type",
        "SELECT claim_type, count(*) FROM claims WHERE paper_id = 4 "
        "GROUP BY claim_type",
    ),
    SemanticCase(
        "子查询",
        "SELECT count(*) FROM claims WHERE id IN (SELECT id FROM experiments)",
        "SELECT count(*) FROM claims WHERE paper_id = 4 AND id IN "
        "(SELECT id FROM experiments WHERE paper_id = 4)",
    ),
    SemanticCase(
        "逗号连接",
        "SELECT count(*) FROM claims, experiments "
        "WHERE claims.id = experiments.id",
        "SELECT count(*) FROM claims, experiments WHERE claims.paper_id = 4 "
        "AND experiments.paper_id = 4 AND claims.id = experiments.id",
    ),
]


def semantic_section(db: sqlite3.Connection) -> "tuple[int, int]":
    print()
    rule("=")
    print(" 场景五：语义验证（内存 sqlite，改写后真的只看到 paper 4 的行）")
    rule("=")
    passed = 0
    for index, case in enumerate(SEMANTIC, start=1):
        print()
        print(f"[{index}] {case.name}")
        print(f"    输入: {case.sql}")
        try:
            guarded = guard_sql(case.sql, PAPER_ID)
        except SQLGuardError as exc:
            print(f"    结果: 已拦截 —— {exc}")
            print("    判定: FAIL —— 期望放行")
            rule()
            continue
        print(f"    改写: {guarded}")
        try:
            got = db.execute(guarded).fetchall()
            want = db.execute(case.reference).fetchall()
        except sqlite3.Error as exc:
            print(f"    结果: SQL 执行失败 —— {exc}")
            print("    判定: FAIL")
            rule()
            continue
        if got == want:
            print(f"    结果: {got}")
            print("    判定: PASS")
            passed += 1
        else:
            print(f"    结果: {got}  应为 {want}")
            print("    判定: FAIL —— 越权或语义被改写改变")
        rule()
    return passed, len(SEMANTIC)


def tenant_section() -> "tuple[int, int]":
    """Multi-tenant scope: a user id must reach every scope that reads data."""
    print()
    rule("=")
    print(" 场景四：多租户多篇模式 (paper_id=None, user_id=7)")
    rule("=")

    checks = [
        (
            "目标表按用户论文过滤",
            "SELECT model_name FROM experiments",
            ["experiments.paper_id IN (SELECT id FROM papers WHERE user_id = 7)"],
        ),
        (
            "目录表按 user_id 过滤",
            "SELECT id, title FROM papers",
            ["papers.user_id = 7"],
        ),
        (
            "JOIN 同时覆盖目录表和目标表",
            "SELECT * FROM claims JOIN papers ON claims.paper_id = papers.id",
            [
                "claims.paper_id IN (SELECT id FROM papers WHERE user_id = 7)",
                "papers.user_id = 7",
            ],
        ),
        (
            "行尾注释不能吞掉用户谓词",
            "SELECT count(*) FROM claims -- 查询全部",
            [
                "claims.paper_id IN (SELECT id FROM papers WHERE user_id = 7)",
            ],
        ),
    ]

    passed = 0
    for name, sql, needles in checks:
        print(f"  [多租户] {name}")
        try:
            out = guard_sql(sql, None, 7)
        except SQLGuardError as exc:
            print(f"    结果: REJECT ({exc})")
            print("    判定: FAIL")
            rule()
            continue
        missing = [needle for needle in needles if needle not in out]
        if missing:
            print(f"    结果: {out}")
            print(f"    缺少: {missing}")
            print("    判定: FAIL")
        else:
            print(f"    结果: {out}")
            print("    判定: PASS")
            passed += 1
        rule()

    return passed, len(checks)


def main() -> int:
    print()
    rule("=")
    print(" guard_sql 安全网关测试")
    rule("=")
    print(" 说明: 单篇模式必须注入 paper_id；多篇模式不注入，但必须读可见表。")
    print("       前一~三节查改写文本，第四节用内存 sqlite 真跑一遍看语义。")

    results = [
        section("场景一：单篇会话模式 (paper_id = 4)", SINGLE),
        section("场景二：多篇会话模式 (paper_id = None)", MULTI),
        section("场景三：回归用例（曾经真实出过的漏洞）", REGRESSION),
        tenant_section(),
    ]

    db = build_fixture()
    try:
        results.append(semantic_section(db))
    finally:
        db.close()

    passed = sum(p for p, _ in results)
    total = sum(t for _, t in results)

    print()
    rule("=")
    print(f" 汇总: {passed}/{total} 通过")
    for (p, t), title in zip(
        results, ["场景一", "场景二", "场景三", "场景四", "场景五"]
    ):
        print(f"   {title}: {p}/{t}")
    if passed == total:
        print(" 结论: 以上用例全部符合预期。")
        print("       这不等于网关绝对安全 —— 场景三、四的漏洞当初也是全绿通过。")
    else:
        print(" 结论: 有用例不符合预期，见上方 FAIL。")
    rule("=")
    print()

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
