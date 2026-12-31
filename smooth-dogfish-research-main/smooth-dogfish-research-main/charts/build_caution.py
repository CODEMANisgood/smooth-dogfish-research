import pandas as pd, numpy as np, json, pathlib
out='/mnt/project-files/charts/'
CODE=pathlib.Path(__file__).read_text()
cs=pd.read_csv('/mnt/project-files/LIS_Catch_Data_1101.csv')
sp={'BUTTERFISH_NUM':'Butterfish','SPOTTEDHAKE_NUM':'Spotted hake','WINTERFL_NUM':'Winter flounder','LITTLESKATE_NUM':'Little skate','SILVERHAKE_NUM':'Silver hake','REDHAKE_NUM':'Red hake','FOURSPOTFL_NUM':'Fourspot flounder'}
for c in sp: cs[c]=pd.to_numeric(cs[c],errors='coerce')
cs['season']=cs.Season.str.strip().map({'SP':'Spring','FA':'Fall'})
def dump(name,rows,label):
    json.dump({'rows':rows,'meta':[{'label':'build_caution.py','value':CODE,'type':'code','lang':'python'},{'label':'Input','value':'LIS_Catch_Data_1101.csv'},{'label':'Output','value':label}]},open(out+name,'w'),allow_nan=False)
Y=[];S=[]
for c,n in sp.items():
    for y,d in cs.groupby('Year'):
        Y.append({'year':int(y),'species':n,'mean_per_tow':round(float(d[c].mean()),2),'median_per_tow':float(d[c].median()),'pct_tows_with_catch':round(float((d[c]>0).mean()*100),1),'tows':int(len(d))})
    for (y,s),d in cs.groupby(['Year','season']):
        S.append({'year':int(y),'season':s,'species':n,'mean_per_tow':round(float(d[c].mean()),2),'tows':int(len(d))})
dump('caution_by_year.json',Y,'Per year, per species: mean and median count per tow, percent of tows that caught any (spring+fall tows)')
dump('caution_by_season.json',S,'Per year and season, per species: mean count per tow')
b=cs.BUTTERFISH_NUM.sort_values(ascending=False); k=int(len(b)*0.05)
F=[{'species':'Butterfish','tows':int(len(b)),'top_tows':k,'top5pct_share_of_catch':round(float(b.head(k).sum()/b.sum()*100),1),'mean_per_tow':round(float(b.mean()),1),'median_per_tow':float(b.median()),'max_in_one_tow':int(b.max())}]
dump('butterfish_concentration.json',F,'Butterfish: share of all fish caught 1984-2022 that came from the largest 5% of tows; overall mean, median, max per tow')
print(F)
