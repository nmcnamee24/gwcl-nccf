"""Memory-bounded native MoE scoring; reference training implementation stays intact."""
import numpy as np
from nccf.strategies.moe_adapters import MoEAdaptersStrategy


class BatchedInferenceMoE(MoEAdaptersStrategy):
    def _predict_scores(self,data):
        size=int(self._model.batch_size)
        if size<1:raise ValueError('positive inference batch size required')
        native=super()._predict_scores
        if len(data)<=size:return native(data)
        return np.concatenate([native(data[start:start+size]) for start in range(0,len(data),size)])

    def additional_info(self):
        return dict(super().additional_info(),internal_inference_batch_size=self._model.batch_size)
