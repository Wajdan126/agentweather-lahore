"""Serialize genuine SHAP explanations without float32 accumulation loss."""
import math
import numpy as np


def serialize_explanation(model, explanation, names):
    values=np.asarray(explanation.values,dtype=np.float64).reshape(-1)
    if len(values)!=len(names):
        raise ValueError('SHAP contributions must match their feature names')
    base=float(np.asarray(explanation.base_values).reshape(-1)[0])
    contributions=[{'feature':name,'shap_value':float(value)} for name,value in zip(names,values)]
    return {'model':model,'method':'SHAP','horizon_hours':24,'base_value':base,
            'raw_prediction':base+math.fsum(row['shap_value'] for row in contributions),
            'contributions':contributions}
