"""Conservative training eligibility for observed forward labels."""
import pandas as pd

def eligible_history(frame,cutoff):
 x=frame.copy();at=pd.Timestamp(cutoff)
 if at.tzinfo is None:raise ValueError('Timezone required')
 pred=pd.to_datetime(x.prediction_cutoff,utc=True,errors='coerce');label=pd.to_datetime(x.label_available_at,utc=True,errors='coerce')
 certified=x.get('regular_session_verified',pd.Series(False,index=x.index)).eq(True)
 return x[certified & pred.notna() & label.notna() & (pred<label) & (label<at)].copy()
