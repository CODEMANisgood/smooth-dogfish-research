import pandas as pd, numpy as np, json, os, pathlib
out='/mnt/project-files/charts/'; os.makedirs(out,exist_ok=True)
CODE=pathlib.Path(__file__).read_text()
f='/mnt/project-files/DataReq_BSB,SMD,RCR_84-2024.xlsx'
num=lambda s: pd.to_numeric(s,errors='coerce')
tows=pd.read_excel(f,sheet_name='LISTS_Tows 1984-2024',header=4)
tows['sid']=tows['Sample Number'].astype(str).str.strip()
for c in ['Depth (m)','BotTemp','BotSalin']: tows[c]=num(tows[c])
def counts(sheet,col):
    d=pd.read_excel(f,sheet_name=sheet,header=4); d['sid']=d['Sample Number'].astype(str).str.strip()
    return d.groupby('sid')[col].apply(lambda s: num(s).sum())
tows['smd']=tows.sid.map(counts('LISTS Cnts&Wght_SMD','TotalCount')).fillna(0)
tows['bsb']=tows.sid.map(counts('LISTS Cnts&Wght_BSB','TotalCount')).fillna(0)
tows['rcr_kg']=tows.sid.map(counts('LISTS Wght_RCR','TotalWeight'))
tows.loc[(tows.Year>=1992)&tows.rcr_kg.isna(),'rcr_kg']=0
SEAS={'SP':'Spring','FA':'Fall'}; tows['season']=tows.Season.astype(str).str.strip().map(SEAS)
def dump(name,rows,label,inp):
    json.dump({'rows':rows,'meta':[{'label':'build.py','value':CODE,'type':'code','lang':'python'},{'label':'Input','value':inp},{'label':'Output','value':label}]},open(out+name,'w'),allow_nan=False)
def clean(df): return json.loads(df.to_json(orient='records'))

# A: yearly index (mean count per standard tow) by season
g=tows.groupby(['Year','season'])
A=[]
for (y,s),d in g:
    for sp,col in [('Smooth dogfish','smd'),('Black sea bass','bsb')]:
        A.append({'year':int(y),'season':s,'species':sp,'mean_per_tow':round(d[col].mean(),2),'tows':int(len(d))})
dump('index_by_year.json',A,'Mean count per tow by year, season, species (spring+fall index tows; tows with no catch count as 0)','DataReq_BSB,SMD,RCR_84-2024.xlsx: LISTS_Tows, LISTS Cnts&Wght_SMD, LISTS Cnts&Wght_BSB')

# A2: headline: SMD per tow all seasons, two periods
def per(a,b): d=tows[(tows.Year>=a)&(tows.Year<=b)]; return round(d.smd.mean(),2), int(len(d))
H=[]
for lab,(a,b) in {'1984-1993':(1984,1993),'2015-2024':(2015,2024)}.items():
    m,n=per(a,b); H.append({'period':lab,'smd_per_tow':float(m),'tows':n})
dump('smd_periods.json',H,'Smooth dogfish mean count per tow, first vs last 10 survey years (spring+fall)','same workbook')

# B: SMD by bottom temperature (1 C bins), season
t=tows.dropna(subset=['BotTemp']).copy(); t['temp_c']=np.floor(t.BotTemp).astype(int)
B=t.groupby(['season','temp_c']).agg(mean_per_tow=('smd','mean'),pct_tows_with_smd=('smd',lambda s:(s>0).mean()*100),tows=('smd','size')).reset_index()
B=B[B.tows>=20]; B.mean_per_tow=B.mean_per_tow.round(2); B.pct_tows_with_smd=B.pct_tows_with_smd.round(1)
dump('smd_by_bottom_temp.json',clean(B),'Smooth dogfish catch per tow by 1 C bottom-temperature bin (bins with >=20 tows; tows missing temp dropped)','same workbook')

# C: SMD by stratum
tows['depth_label']=num(tows['Depth Interval']).map({1:'0-9 m',2:'9.1-18.2 m',3:'18.3-27.3 m',4:'27.4+ m'})
tows['sed_label']=tows.SedType.astype(str).str.strip().map({'M':'Mud','S':'Sand','T':'Transitional'})
C=tows.groupby(['season','depth_label','sed_label']).agg(mean_per_tow=('smd','mean'),tows=('smd','size')).reset_index()
C.mean_per_tow=C.mean_per_tow.round(2)
dump('smd_by_stratum.json',clean(C),'Smooth dogfish mean count per tow by depth interval x sediment, all years 1984-2024','same workbook')

# D: 13 species from CSV, mean per tow per year (spring+fall)
cs=pd.read_csv('/mnt/project-files/LIS_Catch_Data_1101.csv')
names={'BUTTERFISH_NUM':'Butterfish','SCUP_NUM':'Scup','SUMMERFL_NUM':'Summer flounder','BSB_NUM':'Black sea bass','STRIPEDSR_NUM':'Striped searobin','NORTHERNSR_NUM':'Northern searobin','WINDOWPANEFL_NUM':'Windowpane','FOURSPOTFL_NUM':'Fourspot flounder','WINTERFL_NUM':'Winter flounder','SPOTTEDHAKE_NUM':'Spotted hake','SILVERHAKE_NUM':'Silver hake','REDHAKE_NUM':'Red hake','LITTLESKATE_NUM':'Little skate'}
for c in names: cs[c]=num(cs[c])
D=[]
for y,d in cs.groupby('Year'):
    for c,n in names.items(): D.append({'year':int(y),'species':n,'mean_per_tow':round(float(d[c].mean()),2),'tows':int(len(d))})
dump('species_by_year.json',D,'Mean count per tow by year for the 13 species in the catch CSV (spring+fall)','LIS_Catch_Data_1101.csv')
print(H); print(B.to_string()); print(C.to_string()); print(len(A),len(D))
print(cs[list(names)].isna().sum().sum())
