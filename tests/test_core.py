import sys, json, numpy as np, pandas as pd
import pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from xdsnet.losses import class_weights, sampling_probabilities
from xdsnet.metrics import classification_metrics, aggregate_subjects, cluster_bootstrap, cm_metrics, selective_curve
from xdsnet.data import CLASS_NAMES
y=np.array([0]*700+[1]*200+[2]*90+[3]*10)
w=class_weights(y,4,1.0); assert abs(w[y].mean()-1)<1e-9
# balanced weights: per-class total weight equal
tot=[w[k]*(y==k).sum() for k in range(4)]; assert np.allclose(tot,tot[0]), tot
p=sampling_probabilities(y,4,1.0); cls=[p[y==k].sum() for k in range(4)]; assert np.allclose(cls,0.25), cls
p0=sampling_probabilities(y,4,0.0); assert np.allclose(p0,1/len(y))
ps=sampling_probabilities(y,4,0.5); c=[ps[y==k].sum() for k in range(4)]; assert np.allclose(np.array(c)/np.sqrt([700,200,90,10]), c[0]/np.sqrt(700))
# metrics vs perfect
P=np.eye(4)[y]*0.97+0.0075
m=classification_metrics(y,P,CLASS_NAMES); assert m['accuracy']==1 and m['macro_f1']==1 and abs(m['mcc']-1)<1e-12
# missing class in truth -> macro over present classes
yv=y[y!=3]; Pv=np.eye(4)[yv]; Pv[:5]=[0,0,0,1]
mv=classification_metrics(yv,Pv,CLASS_NAMES); assert mv['classes_in_macro']==CLASS_NAMES[:3]
print('screening', m['screening'])
# aggregation
df=pd.DataFrame({'subject_id':['a','a','a','b','b'],'label':[1,1,1,0,0],'p0':[.6,.6,.1,.9,.2],'p1':[.4,.4,.9,.1,.8],'p2':0,'p3':0})
mean=aggregate_subjects(df,'mean'); vote=aggregate_subjects(df,'vote')
assert mean.set_index('subject_id').loc['a',['p0','p1']].values.argmax()==1
assert vote.set_index('subject_id').loc['a',['p0','p1']].values.argmax()==0
print(mean); print(vote)
ci=cluster_bootstrap(np.repeat(np.arange(50),20), np.repeat(np.arange(50)%2,20), np.eye(4)[np.repeat(np.arange(50)%2,20)], n_boot=200)
print(ci)
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, balanced_accuracy_score, recall_score
rng=np.random.default_rng(0)
for _ in range(50):
    yt=rng.integers(0,4,500); yt[yt==3]=rng.integers(0,3,(yt==3).sum()) if rng.random()<.5 else 3
    yp=np.where(rng.random(500)<.6,yt,rng.integers(0,4,500))
    c=cm_metrics(confusion_matrix(yt,yp,labels=range(4)))
    assert abs(c['macro_f1']-f1_score(yt,yp,labels=sorted(set(yt)),average='macro',zero_division=0))<1e-12
    assert abs(c['mcc']-matthews_corrcoef(yt,yp))<1e-12
    assert abs(c['balanced_accuracy']-balanced_accuracy_score(yt,yp))<1e-12
    assert abs(c['very_mild_recall']-recall_score(yt==1,yp==1))<1e-12
print('cm_metrics == sklearn on 50 random cases')
print('ALL CORE TESTS PASSED')
