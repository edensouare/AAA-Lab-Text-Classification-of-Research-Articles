Extract once in a private Codespace with ANTHROPIC_API_KEY configured. Keep the same extracted directory and batch state across steps to avoid duplicate charges. Do not commit the data or batch files. From the extracted folder run

python -m pip install --upgrade anthropic
python screen.py preview
python screen.py pilot

The pilot and remaining commands incur API charges. Repeat the following until AAA_opus_v2_pilot.csv appears.

python screen.py check

Inspect the 50 decisions. The original runner's $45 projection gate is an estimate, not a spending cap. If satisfied, run once

python screen.py remaining

Repeat python screen.py check until AAA_opus_v2_results.csv appears. Then run

python compare.py

This prints transition counts and saves changed.csv, including any failed decisions marked Needs Review. Baseline labels are used only by compare.py. The original seed, record order, model and article message format are preserved. The four added exclusions extend the output schema. Each user message is a JSON object with title and abstract.
