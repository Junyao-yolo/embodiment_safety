"""Build the paper table from completed FORGE rollouts."""
import json
import os
from datetime import datetime
from pathlib import Path
from html import escape
from zipfile import ZipFile, ZIP_DEFLATED
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/forge"
TITLE = "FORGE_三任务基线对比"
methods = ("FORGE（PPO 专家）", "DP-BC（100 epoch）")
tasks = (("nut_thread", "NutThread"), ("peg_insert", "PegInsert"), ("gear_mesh", "GearMesh"))
groups = ("任务", "方法", "状态＋力觉", "状态＋力觉＋双视觉")
sub = ("成功／总回合", "成功率")
w = Workbook()
sheet = w.active
sheet.title = "闭环评测"
refs = w.create_sheet("逐回合证据")
refs.append(("任务", "方法", "输入组", "已完成", "选中 epoch（DP）", "逐回合记录"))
sheet.append((groups[0], groups[1], groups[2], None, groups[3]))
sheet.append((None,None,*sub,*sub))
for address in ("A1:A2","B1:B2","C1:D1","E1:F1"):
    sheet.merge_cells(address)
rows = []
def result(task, key, label, method):
    folder = ROOT / "outputs/runs/forge" / task
    if key == "ppo":
        run = folder / ("ppo_expert_epoch300" if task == "nut_thread" else "ppo_expert")
    else:
        run = folder / "diffusion_policy" / (key+"100_seed42_100epochs")
    path = run / "test/rollouts/summary.json"
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        data = {"episodes": [], "completed": 0}
    n = len(data["episodes"])
    assert n == data["completed"]
    ep = json.loads((run/"selection.json").read_text())["epoch"] if (run/"selection.json").exists() else None
    refs.append((label, method, groups[3 if key == "synthetic_image" else 2], n, ep, str(path) if n else None))
    if n:
        cell = refs.cell(refs.max_row,6)
        cell.hyperlink = os.path.relpath(path, OUT)
        cell.style = "Hyperlink"
    if n != 1007:
        return (f"已测 {n}/1007" if n else "待测", None)
    assert data["task"] == f"Isaac-Forge-{label}-Direct-v0"
    assert len({(r["seed"],r["slot"]) for r in data["episodes"]}) == n
    count = sum(r["terminal_success"] for r in data["episodes"])
    assert count == data["successes"]
    return (f"{count:,}/{n:,}",count/n)

for task,label in tasks:
    for i, method in enumerate(methods):
        row = (label, method, *result(task, "lowdim" if i else "ppo", label, method),
               *(result(task, "synthetic_image", label, method) if i else ("—",None)))
        sheet.append(row)
        rows.append([("—" if x is None else f"{x:.2%}" if isinstance(x,float) else x) for x in row])
        for c in (4,6):
            sheet.cell(sheet.max_row,c).number_format="0.00%"
for page,widths in [(sheet,[17,25,22,14,22,14]),(refs,[17,25,26,13,22,72])]:
    for i, width in enumerate(widths):
        page.column_dimensions[chr(65+i)].width=width
    for row in page.iter_rows():
        for cell in row:
            cell.alignment=Alignment(horizontal="center",vertical="center")
            if cell.row <= (2 if page is sheet else 1):
                cell.font=Font(bold=True,color="FFFFFF")
                cell.fill=PatternFill("solid",fgColor="254867")
    page.freeze_panes="C3" if page is sheet else "A2"
note="DP-BC 每任务 100 条训练、10 条独立验证，按验证损失选 checkpoint。双视觉为外部与腕部的轨迹近似重渲染。FORGE 使用发布的 PPO 权重及原生策略观测，归入低维输入组；DP 使用公开数据中的 state、ft、ft_noisy。"
stamp=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
sheet.append((note,)); sheet.merge_cells(start_row=sheet.max_row,start_column=1,end_row=sheet.max_row,end_column=6)
sheet.cell(sheet.max_row,1).alignment=Alignment(wrap_text=True);sheet.row_dimensions[sheet.max_row].height=42
sheet.append(("统计时间 "+stamp,))
tmp = OUT / (TITLE+".tmp.xlsx"); w.save(tmp); tmp.replace(OUT/(TITLE+".xlsx"))
def para(s):
    return '<w:p><w:r><w:t>'+escape(str(s))+'</w:t></w:r></w:p>'
def cell(s, span=1):
    return '<w:tc><w:tcPr><w:gridSpan w:val="'+str(span)+'"/></w:tcPr>'+para(s)+'</w:tc>'
tr=lambda cs: '<w:tr>'+''.join(cs)+'</w:tr>'
borders=''.join('<w:'+k+' w:val="single" w:sz="4" w:color="999999"/>' for k in ("top","left","bottom","right","insideH","insideV"))
table='<w:tbl><w:tblPr><w:tblBorders>'+borders+'</w:tblBorders></w:tblPr><w:tblGrid>'+''.join('<w:gridCol w:w="'+str(v)+'"/>' for v in (1350,2050,1480,1000,1480,1000))+'</w:tblGrid>'+tr([cell(groups[0]),cell(groups[1]),cell(groups[2],2),cell(groups[3],2)])+tr([cell(x) for x in ("","",*sub,*sub)])+''.join(tr([cell(x) for x in row]) for row in rows)+'</w:tbl>'
tmp=OUT/(TITLE+".tmp.docx")
with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml",'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    z.writestr("_rels/.rels",'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
    z.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+para("FORGE 三任务闭环评测")+table+para(note)+para("统计时间 "+stamp)+'</w:body></w:document>')
tmp.replace(OUT/(TITLE+".docx"))
print(stamp, rows, flush=True)
