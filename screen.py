"""AAA Lab Opus screening. Run preview, pilot, check, remaining, check."""
import argparse, csv, hashlib, json, os, random, subprocess, sys, fcntl
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
EXCLUSIONS = [f"ex{i:02}" for i in range(1, 12)]
INCLUSIONS = [f"in{i:02}" for i in range(1, 9)]
FIELDS = [
    "opus_model", *EXCLUSIONS, *INCLUSIONS, "opus_decision",
    "opus_confidence_pct", "opus_explanation", "opus_input_tokens",
    "opus_output_tokens",
]

YES_NO = {"type": "string", "enum": ["Yes", "No"]}


def answer_group(keys):
    return {
        "type": "object",
        "properties": {key: YES_NO for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


SCHEMA = {
    "type": "object",
    "properties": {
        "exclusions": answer_group(EXCLUSIONS),
        "inclusions": {
            "anyOf": [answer_group(INCLUSIONS), {"type": "null"}],
        },
        "decision": {"type": "string", "enum": ["Include", "Exclude"]},
        "confidence_pct": {"type": "integer"},
        "explanation": {"type": "string"},
    },
    "required": ["exclusions", "inclusions", "decision", "confidence_pct", "explanation"],
    "additionalProperties": False,
}


def screening_prompt():
    return Path("AAA_revised_prompt.txt").read_text(encoding="utf8")
MODEL = "claude-opus-5-6"

def parse(response):
    if response.stop_reason != "end_turn":
        raise ValueError(f"Claude stopped with {response.stop_reason}")
    result = json.loads(next(block.text for block in response.content if block.type == "text"))
    exclusions = result["exclusions"]
    inclusions = result["inclusions"]
    excluded = "Yes" in exclusions.values()
    if excluded != (inclusions is None):
        raise ValueError("Claude did not follow the exclusion-first rule")
    expected = "Include" if inclusions and "Yes" in inclusions.values() else "Exclude"
    if result["decision"] != expected:
        raise ValueError("Claude's decision conflicts with its criterion answers")
    confidence = result["confidence_pct"]
    if not 0 <= confidence <= 100:
        raise ValueError("Claude returned confidence outside 0–100")
    return {
        "opus_model": response.model,
        **exclusions,
        **(inclusions or {}),
        "opus_decision": result["decision"],
        "opus_confidence_pct": confidence,
        "opus_explanation": result["explanation"],
        "opus_input_tokens": response.usage.input_tokens,
        "opus_output_tokens": response.usage.output_tokens,
    }



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['preview','pilot','remaining','check'])
    action=parser.parse_args().action
    with open('AAA_full.csv',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=1522 or len({x['ID'] for x in rows})!=1522 or any(
        not x['ID'].isdigit() or not x['Title'].strip() or not x['Abstract'].strip() for x in rows):
        sys.exit('Expected 1,522 unique numeric IDs with titles and abstracts.')
    pilot=set(random.Random(42).sample(range(len(rows)),50))
    prompt=screening_prompt()
    requests=[dict(custom_id='aaa_'+x['ID'],params=dict(model=MODEL,max_tokens=4096,
        system=prompt,messages=[dict(role='user',content=json.dumps(dict(title=x['Title'],abstract=x['Abstract']),ensure_ascii=False))],
        output_config={'format':{'type':'json_schema','schema':SCHEMA}})) for x in rows]
    sig=hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest()
    lock=open('.opus_batch.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    state=Path('opus_v2_batches.json')
    data=json.loads(state.read_text()) if state.exists() else {'signature':sig}
    if data['signature']!=sig: sys.exit('Input or prompt changed. Restore the original files.')
    def save():
        tmp=state.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2))
        tmp.replace(state)
    print(MODEL,'50 pilot + 1472 remaining. No hard spending cap.')
    if action=='preview':
        print("Ready. No API call made. Existing phases:", [k for k in ('pilot','remaining') if k in data])
        return
    if not os.getenv("ANTHROPIC_API_KEY"): sys.exit("Missing ANTHROPIC_API_KEY")
    from anthropic import Anthropic
    ws=os.getenv('ANTHROPIC_WORKSPACE_ID')
    api=Anthropic(default_headers={'anthropic-workspace-id':ws} if ws else {},max_retries=0).messages.batches
    if action!='check':
        if action in data: sys.exit('Already submitted or pending. Run check.')
        if action=='remaining' and not data.get('ready'): sys.exit('Check the completed pilot first.')
        subset=[q for i,q in enumerate(requests) if (i in pilot)==(action=='pilot')]
        data[action]='pending'
        save()
        batch=api.create(requests=subset)
        print('Batch ID',batch.id)
        data[action]=batch.id
        save()
        return
    results={}
    for phase in ('pilot','remaining'):
        if phase not in data: continue
        bid=data[phase]
        if bid=='pending': sys.exit('Submission uncertain. Check Console and replace pending in opus_v2_batches.json with the batch ID. Remove that entry only if no batch was created.')
        batch=api.retrieve(bid)
        print(phase,batch.processing_status,batch.request_counts)
        if batch.processing_status!='ended':return
        expected={q['custom_id'] for i,q in enumerate(requests) if (i in pilot)==(phase=='pilot')}
        for item in api.results(bid):
            expected.remove(item.custom_id)
            res=item.result
            if res.type!='succeeded':
                result={'opus_decision':'Needs Review','opus_explanation':str(res)}
            else:
                m=res.message
                try: result=parse(m)
                except (ValueError,KeyError,TypeError,StopIteration,AttributeError) as err:
                    result=dict(opus_decision='Needs Review',opus_explanation=str(err),opus_input_tokens=m.usage.input_tokens,opus_output_tokens=m.usage.output_tokens)
            results[item.custom_id]=result
        if expected:sys.exit('Incomplete download. Run check again.')
    if not results:sys.exit('Run pilot first.')
    path='AAA_opus_v2_results.csv' if 'remaining' in data else 'AAA_opus_v2_pilot.csv'
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+FIELDS)
        w.writeheader()
        for row,q in zip(rows,requests):
            if q['custom_id'] in results:w.writerow({**row,**results[q['custom_id']]})
    cost=sum(2*x.get('opus_input_tokens',0)+10*x.get('opus_output_tokens',0) for x in results.values())/1e6
    flags=sum(x['opus_decision']=='Needs Review' for x in results.values())
    print(path,'Review:',flags,'Estimated usage $%.2f, projected total $%.2f'%(cost,cost*1522/len(results)))
    if len(results)==50:
        data['ready']=flags==0 and cost*1522/50<=45
        save()
        if not data['ready']:print('Remaining submission paused. Review failures or projected spend above $45.')
if __name__=='__main__':main()
