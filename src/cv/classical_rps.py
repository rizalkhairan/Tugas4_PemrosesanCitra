from __future__ import annotations
import json,time
from io import BytesIO
from pathlib import Path
import cv2
from PIL import Image
from .rps_artifacts import load_artifact
from .rps_data import CLASS_NAMES,decode_image
from .rps_detection import detect_hand
from .rps_features import FeatureConfig,crop_box,extract_features,hog_visualization,normalize_roi
from ..results import DetectionResult,ProcessingStep

class ClassicalRpsDetector:
    def __init__(self,artifact_root:Path|None=None):
        self._root=artifact_root or Path(__file__).resolve().parents[2]/"model"/"classical-rps"; self._bundle=None
    def detect(self,image:bytes)->DetectionResult:
        bundle=self._load(); started=time.perf_counter(); source=decode_image(image); cb,db=bundle["classifier"],bundle["detector"]; cf=FeatureConfig(**cb["feature"]); df=FeatureConfig(**db["feature"]); detection,_=detect_hand(source,db["model"],df,db["scan"])
        steps=[ProcessingStep("Input image",_png(source))]
        if not detection:
            return DetectionResult("Recognition failed: no hand located",steps,(time.perf_counter()-started)*1000)
        annotated=source.copy(); x1,y1,x2,y2=detection.box.as_int(); cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,255,0),3); cv2.putText(annotated,f"hand {detection.score:.2f}",(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
        roi=crop_box(source,detection.box); value=int(cb["model"].predict(extract_features(roi,cf).reshape(1,-1))[0]); steps.extend([ProcessingStep("Hand localization",_png(annotated)),ProcessingStep("Normalized hand ROI",_png(normalize_roi(roi,cf))),ProcessingStep("HOG visualization",_png(hog_visualization(roi,cf)))])
        return DetectionResult(CLASS_NAMES[value],steps,(time.perf_counter()-started)*1000)
    def _load(self):
        if self._bundle is None:
            pointer=self._root/"selected.json"
            if not pointer.is_file(): raise FileNotFoundError(f"No selected classical RPS model. Train experiments first: {pointer}")
            data=json.loads(pointer.read_text()); self._bundle=load_artifact(self._root/data["artifact"])
            if self._bundle["kind"]!="end_to_end": raise ValueError("Selected artifact is not end-to-end")
        return self._bundle
def _png(array)->bytes:
    with BytesIO() as output: Image.fromarray(array).save(output,format="PNG"); return output.getvalue()
