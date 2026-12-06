import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Physical-Engineering's Last Exam (PLE) — dev set exploration

Source: `google/physical-engineerings-last-exam` (gated; cc-by-4.0, [arXiv:2610.30537](https://arxiv.org/abs/2610.30537)).
This notebook explores the **task cards** (`data/task_cards.parquet`) and `release.json`.
Per-task workspaces (`tasks/<id>/`) are not downloaded here.

Per the dataset terms: don't train/fine-tune/distill on this data, don't expose it to a model being evaluated, don't redistribute.
""")

code("""
import json, re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_colwidth", 80, "display.width", 200)
DATA = Path("data")
df = pd.read_parquet(DATA / "task_cards.parquet")
release = json.loads((DATA / "release.json").read_text())
print(df.shape)
df.dtypes
""")

md("## 1. Overview")
code("""
df[["task_id", "title", "domain", "grading", "rubric_criteria", "agent_timeout_min"]]
""")
code("""
print("release:", release["name"], release["version"], "| split:", release["split"], "| tasks:", len(release["tasks"]))
print("unique task_ids:", df.task_id.nunique(), "| unique values per column:")
df.drop(columns=["input_files", "deliverables", "mcp_servers"]).nunique()
""")

md("## 2. Discipline and grading mode")
code("""
ct = pd.crosstab(df.domain_name, df.grading, margins=True)
display(ct)
ct.drop(index="All", columns="All").plot.barh(stacked=True, figsize=(8, 3.5), title="Dev tasks by discipline and grading mode")
plt.xlabel("tasks"); plt.tight_layout(); plt.show()
""")
code("""
# Resources and time limits (README says uniform 6h limit)
display(df[["agent_timeout_min", "cpus", "memory_mb"]].describe().T)
df.groupby("domain_name")[["cpus", "memory_mb"]].agg(["min", "max"])
""")
code("""
# Rubric size for rubric / judge graded tasks
r = df[df.rubric_criteria > 0].sort_values("rubric_criteria")
display(r[["task_id", "grading", "llm_judge", "rubric_criteria"]])
r.set_index("task_id").rubric_criteria.plot.barh(figsize=(8, 6), title="Rubric criteria per task")
plt.tight_layout(); plt.show()
""")

md("## 3. Instructions (the prompt the agent sees)")
code("""
df["instr_chars"] = df.instruction.str.len()
df["instr_words"] = df.instruction.str.split().str.len()
display(df.groupby("domain_name").instr_words.describe().round(0))
df.set_index("task_id").instr_words.sort_values().plot.barh(figsize=(8, 7), title="Instruction length (words)")
plt.tight_layout(); plt.show()
""")
code("""
# Most common section headings across instructions
heads = df.instruction.str.findall(r"(?m)^#{1,3} (.+)$").explode().str.strip().str.lower()
heads.value_counts().head(15)
""")
code("""
# Read one task in full — change the id to browse
tid = "data-hall-mep-routing"
row = df.set_index("task_id").loc[tid]
print(row.title, "|", row.domain_name, "|", row.grading, "\\n")
print(row.summary, "\\n")
print(row.instruction)
""")

md("## 4. Input files and deliverables")
code("""
files = df[["task_id", "domain_name", "input_files"]].explode("input_files").dropna(subset=["input_files"])
files = pd.concat([files.drop(columns="input_files").reset_index(drop=True),
                   pd.json_normalize(files.input_files.tolist())], axis=1)
files["ext"] = files.format.str.lower()
print(len(files), "input files,", round(files.bytes.sum() / 1e6, 1), "MB total (declared)")
files.head()
""")
code("""
display(files.groupby("ext").agg(n=("path", "size"), MB=("bytes", lambda s: round(s.sum() / 1e6, 2)), tasks=("task_id", "nunique"))
        .sort_values("n", ascending=False))
files.ext.value_counts().head(12).plot.barh(figsize=(7, 4), title="Input files by format").invert_yaxis()
plt.tight_layout(); plt.show()
""")
code("""
per_task = files.groupby("task_id").agg(n_files=("path", "size"), MB=("bytes", lambda s: s.sum() / 1e6))
per_task = df.set_index("task_id")[["domain_name"]].join(per_task).fillna(0)
display(per_task.sort_values("MB", ascending=False).round(2).head(10))
fig, ax = plt.subplots(figsize=(6, 4))
for d, g in per_task.groupby("domain_name"):
    ax.scatter(g.n_files, g.MB.clip(lower=0.01), label=d)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("input files"); ax.set_ylabel("MB")
ax.legend(); ax.set_title("Workspace size per task"); plt.show()
""")
code("""
# Deliverables: what does each task have to produce?
dl = df[["task_id", "domain_name", "deliverables", "final_message"]].explode("deliverables")
dl["ext"] = dl.deliverables.str.extract(r"\\.([A-Za-z0-9]+)$")[0].str.lower()
print("tasks needing a final chat message:", int(df.final_message.sum()))
display(dl.ext.value_counts())
display(pd.crosstab(dl.domain_name, dl.ext))
df.assign(n_deliverables=df.deliverables.str.len()).n_deliverables.value_counts().sort_index()
""")
code("""
# MCP servers / tools exposed to the agent
mcp = df[["task_id", "mcp_servers"]].explode("mcp_servers")
print("tasks with MCP servers:", df.mcp_servers.str.len().gt(0).sum())
mcp.mcp_servers.map(lambda x: x if isinstance(x, str) else (x.get("name") if isinstance(x, dict) else x)).value_counts(dropna=False)
""")

md("## 5. Summaries and keyword view")
code("""
for d, g in df.groupby("domain_name"):
    print(f"\\n== {d} ({len(g)})")
    for _, r in g.iterrows():
        print(f"  - [{r.grading}] {r.title}: {r.summary}")
""")
code("""
# Related task families (shared name prefix / '-offset' style variants)
ids = df.task_id.tolist()
pairs = [(a, b) for a in ids for b in ids if a < b and (b.startswith(a) or a.startswith(b) or a.rsplit("-", 1)[0] == b.rsplit("-", 1)[0])]
pairs
""")
code("""
# Cross-check task cards against release.json (file counts / bytes of the full workspaces)
rel = pd.DataFrame(release["tasks"]).set_index("task_id")
m = df.set_index("task_id").join(rel, how="outer")
print("only in cards:", m.files.isna().sum(), "| only in release:", m.domain.isna().sum())
m["workspace_MB"] = m.bytes / 1e6
display(m[["domain_name", "grading", "files", "workspace_MB"]].sort_values("workspace_MB", ascending=False).round(1).head(10))
m.groupby("domain_name").workspace_MB.agg(["count", "sum", "median"]).round(1)
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "explore.ipynb")
