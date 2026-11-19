import json,statistics as st,sys
rows=[json.loads(l) for l in open(r'k:\NLP\ml_pipeline\runs.jsonl',encoding='utf-8')]
g={}
for r in rows: g.setdefault(r['config_id'],[]).append(r)
def agg(v): return {'mean':st.mean(v),'sd':(st.stdev(v) if len(v)>1 else None)}
out={}
for cid,rs in g.items():
    m=[r['dev']['metrics'] for r in rs]
    d={'name':rs[0]['name'],'seeds':[r['seed'] for r in rs],'dev_langs':rs[0]['dev']['langs'],'train_langs':rs[0]['train']['langs'],
       'macro_f1':agg([x['macro_f1'] for x in m]),'bal_acc':agg([x['balanced_accuracy'] for x in m]),'acc':agg([x['accuracy'] for x in m]),
       'recall':{c:agg([x['per_class'][c]['recall'] for x in m]) for c in ['FAVOUR','AGAINST','NONE']},
       'f1':{c:agg([x['per_class'][c]['f1'] for x in m]) for c in ['FAVOUR','AGAINST','NONE']},
       'lang':{L:agg([x['per_language'][L]['macro_f1'] for x in m]) for L in m[0].get('per_language',{})}}
    out[cid]=d
guard=json.load(open(r'k:\NLP\ml_pipeline\.guard_state.json'))
json.dump({'configs':out,'n_runs':len(rows),'holdout_touches':guard['test_touches']},open(sys.argv[1],'w'),indent=1)
print(len(rows),'runs', {k:(v['name'][:30],len(v['seeds'])) for k,v in out.items()})
