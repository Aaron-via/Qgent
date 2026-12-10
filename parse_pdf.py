#!/usr/bin/env python3
"""Pipeline stage 1: PDF -> content_tree.json.

For every PDF in ./pdfs, MinerU converts the document to Markdown, then
build_content_tree turns that Markdown into the structured JSON tree:

    ./pdfs/<name>.pdf  ->  ./parsed/<name>/content_tree.json

MinerU is driven through the `mineru-kit` CLI from ./.venv.  It runs
standalone — no doclib/parse-server daemon is involved — and its markdown
output inlines figure images as base64 data URIs, which is what
build_content_tree expects for image blocks.

Two MinerU CLI details this script works around:

  * `-p` is a page range, not the input path, and `mineru parse` silently
    defaults to the first 10 pages.  We always pass "-p all".
  * Only the `mineru-kit` route inlines images; `mineru parse` renders them
    as `![Image block]` placeholders, which would drop every figure.

A third source is used for table values: when MinerU merges several printed
rows into one cell (``71.533.9170.093``), the PDF text layer still has them
apart.  pdf_text_layer splits such a cell only when every part is a number
printed on the table's page.  `--no-pdf-text-layer` turns this off; a scanned
PDF without a text layer is left untouched.
"""

from __future__ import annotations
'''
专业：这是一个未来特性导入，它让 Python 将所有类型注解变成“惰性求值”（lazy evaluation）——也就是把注解当作字符串存储，而不是立即计算。

大白话：让你写类型注解时更自由，不会因为引用还没定义的类而报错。

class Node:
    def get_child(self) -> Node:  # ❌ NameError: name 'Node' is not defined
        ...
------------------------------------------------------------------------------

from __future__ import annotations

class Node:
    def get_child(self) -> Node:  # ✅ 没问题！注解被当成字符串 "Node" 存起来了
        ...

'''
import argparse #处理命令行参数
import json #读写json
import shutil #shell utilities,找文件路径
import subprocess #执行外部命令，独立于当前Python进程（即该文件parse_pdf.py启动后的进程）的其他可执行程序。比如mineru-kit，docker，ls，cd
import sys #系统相关，比如退出程序
import tempfile #创建临时文件夹
from pathlib import Path #优雅地处理文件路径 Path是pathlib库中的一个类，pathlib是面向对象路径操作模块

import build_content_tree
import pdf_text_layer

ROOT = Path(__file__).resolve().parent #__file__：当前脚本文件路径，取决于脚本是如何运行的。如果cd了则是相对路径，直接C:/Users\username\Desktop\project\parse_pdf.py，resolve()返回绝对路径，parent返回上级目录，即C:\Users\username\Desktop\project
DEFAULT_PDF_DIR = ROOT / "pdfs"
DEFAULT_PARSED_DIR = ROOT / "parsed"

OUTPUT_NAME = "content_tree.json"
DEFAULT_TIER = "standard"  #解析质量的档位
# MinerU's own default is the first 10 pages; papers are longer than that.
PAGES = "all"


def find_mineru_kit() -> str: #找到mineru-kit的路径，str返回
    found = shutil.which("mineru-kit")#在系统的 PATH 环境变量里挨个目录翻，看看有没有叫 mineru-kit 的可执行文件,找出它的路径
   #eg: C:\Users\username\.venv\Scripts\mineru-kit.exe
    if found:
        return found
    for candidate in (#系统环境变量没找到则去虚拟环境里找
        ROOT / ".venv" / "Scripts" / "mineru-kit.exe",
        ROOT / ".venv" / "bin" / "mineru-kit",
    ):
        if candidate.is_file():#检查文件是否存在
            return str(candidate)
    raise RuntimeError("mineru-kit CLI not found (looked on PATH and in ./.venv)")
#RuntimeError：整个运行环境缺少这个工具
#raise FileNotFoundError("mineru-kit CLI not found") 有这个工具，但文件路径不对

def detail(proc: subprocess.CompletedProcess[str]) -> str: #接受一个叫proc的参数，类型是subprocess.CompletedProcess[str]，返回一个字符串。尖括号里的 [str] 表示这个 CompletedProcess 对象的 stdout 和 stderr 属性都是字符串类型，而不是字节类型。
   #提取错误信息
    """Last non-empty line of stderr, else stdout — MinerU's actual error.""" #因为 MinerU 真正的错误信息往往藏在最后一行
    for stream in (proc.stderr, proc.stdout):
        lines = [line.strip() for line in (stream or "").splitlines() if line.strip()] #多行转到列表，去掉空行和首尾空格
        if lines:
            return lines[-1]#最后一行
    return f"exit code {proc.returncode}"



'''
proc（CompletedProcess 对象）
├── proc.returncode  →  退出码（0=成功，非0=失败）
├── proc.stdout      →  标准输出（命令正常打印的内容）
├── proc.stderr      →  错误输出（命令报错时打印的内容）
└── proc.args        →  当初执行的命令是什么
'''
def to_markdown(
    kit: str, pdf: Path, md_path: Path, tier: str, timeout: int
) -> None:
    cmd = [
        kit,
        "parse",
        str(pdf),
        "-p",
        PAGES,
        "-o",       #指定输出路径
        str(md_path), #指定输出路径
        "-f",
        "markdown",  #指定输出格式为 Markdown
        "--tier",       #指定解析质量档位
        tier,
    ]
    #构造完整命令，eg：mineru-kit parse /path/to/paper.pdf -p all -o /tmp/output.md -f markdown --tier standard
    #shell字符串拼接可能会执行恶意命令，但如果是列表，遇到pdf若为paper.pdf; rm -rf /，则mineru-kit会把它当作一个文件名，连分号本身都是文件名的一部分，而不会被当成命令分隔符，执行rm -rf /命令
    #也就是说会报错文件不存在，而不是直接执行删硬盘
    #没有 Shell 参与，就没有解析环节。? 列表里的每个元素直接被当作独立的参数传给新进程。
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,#把命令的输出（stdout 和 stderr）都抓取下来，不打印到屏幕上，如果不设这个，mineru-kit 的日志会直接刷到终端
            text=True,  #让 stdout 和 stderr 以字符串形式返回（而不是字节）
            encoding="utf-8",
            errors="replace",#如果遇到无法解码的字符，用 �（U+FFFD 替换字符）代替
            timeout=timeout,#如果 mineru-kit 超过指定秒数还没跑完，就抛出 TimeoutExpired 异常
        )
    except subprocess.TimeoutExpired:  #捕获外部进程的超时异常，OOM也不会崩到本进程
        raise RuntimeError(f"mineru-kit parse 超时（>{timeout}s）") from None#正常情况下，Python 会保留原始异常的追踪信息（chain of exceptions）
                                                                            #from None 告诉 Python：隐藏原始异常，只显示我们自己抛出的这个
                                                                            #这样报错信息更干净，用户不会被一堆底层细节吓到
    if proc.returncode != 0:#mineru-kit parse 跑完了但是命令失败，返回码非零
        raise RuntimeError(f"mineru-kit parse 失败: {detail(proc)}")
    if not md_path.is_file():#保险起见还是检查一下——输出路径上真的有 Markdown 文件吗？
        raise RuntimeError("mineru-kit parse 未生成 markdown 文件")


def process(
    pdf: Path,
    kit: str,
    parsed_dir: Path,
    tier: str,
    timeout: int,
    use_text_layer: bool = True,
) -> str:
    """Convert one PDF. Returns a one-line status; raises on failure."""
    out_dir = parsed_dir / pdf.stem   #pdf2 = Path("机器学习综述.pdf")      out_dir = C:\\Qgent\\parsed\\2202.03026v3
                                      #print(pdf2.stem)  # 输出: 机器学习综述
    dest = out_dir / OUTPUT_NAME
    if dest.is_file():  #判断范围：该主机上是否已经存在这个文件，实现幂等性
        return "SKIP: 已存在"

    # MinerU's scratch markdown lives only for the duration of the conversion.
    text_layer: dict | None = None
    with tempfile.TemporaryDirectory(prefix="qgent_mineru_") as tmp:#阅后即焚tmp及里面的所有东西，tree不焚。只要是正常退出（Ctrl+C，报错，with执行完毕），就会删除tmp；如果是系统级灾难，来不及启动清理，也会被操作系统自行清理
        md_path = Path(tmp) / f"{pdf.stem}.md"  #最终路径大概长这样C:\\Users\\kk\\AppData\\Local\\Temp\\qgent_mineru_xxxxxx\\2202.03026v3.md
        to_markdown(kit, pdf, md_path, tier, timeout)
        tree = build_content_tree.build(md_path)  #返回Python字典
        if use_text_layer:
            try:
                text_layer = pdf_text_layer.enrich_tree(tree, pdf)
            except Exception as exc:
                # A missing text layer (or pypdf) must not fail stage 1.
                text_layer = {"error": str(exc)}

    out_dir.mkdir(parents=True, exist_ok=True)#如果没有这个目录就创建它，parents=True表示如果上级目录不存在也一并创建，exist_ok=True表示如果目录已经存在就不报错，默默跳过即可
    #with和上一句连着，在out_dir目录下创建
    with dest.open("w", encoding="utf-8") as fh: #上下文管理器，保证离开这个代码块，无论是正常结束还是异常退出，都会自动关闭文件句柄 fh，避免资源泄漏
        json.dump(tree, fh, ensure_ascii=False, indent=2) #dump：把Python对象序列化成JSON格式写入文件，ensure_ascii=False表示允许非ASCII字符直接写入（比如中文），indent=2表示缩进2个空格，美化输出

    #这里的 out_dir 是 C:\\Qgent\\parsed\\2202.03026v3。
    # 如果 C:\\Qgent\\parsed 存在：它就创建子目录 2202.03026v3。
    #如果 C:\\Qgent\\parsed 不存在：因为加了 parents=True，它会先建 parsed，再建 2202.03026v3。


    blocks = sum(len(section["blocks"]) for section in tree["sections"])  #计算所有 section 中的 block 总数
    suffix = ""
    if text_layer:
        if text_layer.get("error"):
            suffix = f"; pdf-text-layer skipped: {text_layer['error']}"
        elif text_layer.get("recovered_cells"):
            pages = sorted({detail["page"] for detail in text_layer["details"]})
            suffix = (
                f"; pdf-text-layer: {text_layer['recovered_cells']} cell(s) "
                f"on page(s) {', '.join(map(str, pages))}"
            )
    return f"OK: {len(tree['sections'])} sections, {blocks} blocks{suffix}"




'''
# 创建一个命令行参数解析器,description 提取了文件头部 Docstring 的第一行作为帮助说明,__doc__是本文件头部三引号注释里面的全部内容
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])

# 定义命令行参数：--pdf-dir,指定输入的 PDF 文件夹路径，默认是当前目录下的 pdfs
parser.add_argument(
    "--pdf-dir", type=Path, default=DEFAULT_PDF_DIR, help="input PDF directory"
)

# 定义命令行参数：--out-dir,指定解析结果输出的文件夹路径，默认是当前目录下的 parsed
parser.add_argument(
    "--out-dir", type=Path, default=DEFAULT_PARSED_DIR, help="output directory"
)

# 定义命令行参数：--tier，指定 MinerU 的解析质量档位，只能在给定的四个选项里选，默认是 standard
parser.add_argument(
    "--tier",
    default=DEFAULT_TIER,
    choices=("flash", "basic", "standard", "advanced"),
    help="MinerU parse tier (flash is text-only: no tables or images)",
)

# 定义命令行参数：--timeout，设置单篇论文解析的超时时间（秒），默认 3600 秒即一小时
parser.add_argument(
    "--timeout",
    type=int,
    default=3600,
    help="seconds to let MinerU finish one document",
)

# 解析用户实际敲入的命令行参数，把所有结果打包赋值给 args 对象（后续通过 args.tier 这样取值）
args = parser.parse_args(argv)

---args = {
    "pdf_dir": Path("./my_papers"),  # 转换成了 Path 对象
    "out_dir": Path("C:/.../parsed"),# 因为没传，所以用了默认值
    "tier": "flash",                 # 你传的 flash
    "timeout": 600                   # 自动转成了 int 类型
---}

# 去指定的输入目录里找出所有 pdf 结尾的文件，并排好序
pdfs = sorted(args.pdf_dir.glob("*.pdf"))

# 如果一个 PDF 都没找到，打印提示信息，并正常退出（返回 0 代表没有发生错误）
if not pdfs:
    print(f"没有找到 PDF: {args.pdf_dir}")
    return 0

# 调用 find_mineru_kit 函数，找到外部解析工具 mineru-kit 的绝对路径
kit = find_mineru_kit()

# 在终端打印当前使用的工具路径、解析档位和找到的 PDF 总数，方便用户确认参数
print(f"mineru-kit: {kit}\\ntier      : {args.tier}\\npdfs      : {len(pdfs)} 个\\n")

# 初始化一个失败计数器，记录有多少篇论文没解析成功
failures = 0

# 遍历每一个找到的 PDF 文件
for pdf in pdfs:
    # 打印当前正在处理的 PDF 文件名
    print(pdf.name)
    # try-except 是关键的故障隔离：如果某一篇论文解析崩溃了，只记录异常并继续下一篇，绝不中断整个批处理
    try:
        # 调用核心的 process 函数去解析这篇 PDF，并打印返回的状态（如 OK: X sections）
        print(f"  {process(pdf, kit, args.out_dir, args.tier, args.timeout)}", flush=True)
    except Exception as exc:
        # 如果报错，失败计数器加 1
        failures += 1
        # 打印出具体是哪篇论文失败了，以及失败的原因（错误信息）
        print(f"  FAILED: {pdf.name} — {exc}", flush=True)

# 整个循环跑完后，打印最终的统计结果（总成功数 = 总文件数 - 失败数）
print(f"\\n完成: {len(pdfs) - failures} 成功, {failures} 失败")

# 根据是否有失败任务，返回不同的系统退出码：有失败返回 1，全成功返回 0。方便自动化脚本判断结果
return 1 if failures else 0

'''

def select_pdfs(pdf_dir: Path, only: str | None = None) -> list[Path]:
    """PDFs to parse, optionally narrowed to one stem.

    The web worker passes `only=<task stem>` so that two concurrent ingests
    can never pick up each other's PDFs. The CLI without `--only` keeps the
    original whole-directory behaviour.
    """
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if only:
        # Do not use Path(only).stem: arXiv stems contain dots
        # ("1706.03762v7"), and Path would truncate them to "1706".
        name = Path(only).name
        stem = name[:-4] if name.lower().endswith(".pdf") else name
        pdfs = [pdf for pdf in pdfs if pdf.stem == stem]
    return pdfs


def main(argv: list[str] | None = None) -> int:# argv若传入 None，则parse_args() 自动从 sys.argv[1:] 读取
                                                #若传入列表，则直接用给的参数解析
    # The console codepage on Windows may not encode every character we print.
    sys.stdout.reconfigure(errors="replace")
#Windows 的控制台编码可能不支持某些字符（如中文、特殊符号）
# #errors="replace" 表示遇到无法编码的字符时，用 ? 代替，而不是崩溃
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pdf-dir", type=Path, default=DEFAULT_PDF_DIR, help="input PDF directory"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_PARSED_DIR, help="output directory"
    )
    parser.add_argument(
        "--tier",
        default=DEFAULT_TIER,
        choices=("flash", "basic", "standard", "advanced"),
        help="MinerU parse tier (flash is text-only: no tables or images)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="seconds to let MinerU finish one document",
    )
    parser.add_argument(
        "--no-pdf-text-layer",
        action="store_true",
        help="do not use the PDF text layer to split a cell into the values "
             "MinerU merged (default: use it)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="parse only this PDF stem; the web worker uses this so one "
             "ingest never parses another task's file",
    )
    args = parser.parse_args(argv)

    pdfs = select_pdfs(args.pdf_dir, args.only)
    if not pdfs:
        if args.only:
            print(f"没有找到 PDF: {args.only}")
            return 1
        print(f"没有找到 PDF: {args.pdf_dir}")
        return 0

    kit = find_mineru_kit()
    print(f"mineru-kit: {kit}\ntier      : {args.tier}\npdfs      : {len(pdfs)} 个\n")

    failures = 0
    for pdf in pdfs:
        print(pdf.name)
        try:
            print(
                f"  {process(pdf, kit, args.out_dir, args.tier, args.timeout, use_text_layer=not args.no_pdf_text_layer)}",
                flush=True,
            )
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {pdf.name} — {exc}", flush=True)

    print(f"\n完成: {len(pdfs) - failures} 成功, {failures} 失败")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
