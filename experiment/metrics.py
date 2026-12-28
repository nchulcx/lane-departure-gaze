import numpy as np

def metrics(d,a):
    z=d[['driver','drive','time','lead']].copy();z['a']=np.asarray(a,dtype=bool)
    u=z[z.a];b=u.time.diff().ne(1)|u.driver.ne(u.driver.shift())|u.drive.ne(u.drive.shift())
    false=(u.groupby(b.cumsum()).lead.max()==0).sum()
    pos=z[z.lead>0].copy();pos['first']=pos.time+pos.lead;pos['ahead']=pos.a*pos.lead
    ev=pos.groupby(['driver','drive','first']).ahead.max()
    return dict(n=len(z),events=len(ev),hit=(ev>0).sum(),early=(ev>=2).sum(),false=false,rate=3600*false/len(z),alerts=z.a.sum(),positive=(z.a&(z.lead>0)).sum())
