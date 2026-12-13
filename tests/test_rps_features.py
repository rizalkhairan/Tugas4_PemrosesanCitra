import numpy as np
from src.cv.rps_features import FeatureConfig,extract_features,normalize_roi
def test_feature_is_deterministic():
    image=np.zeros((60,100,3),dtype=np.uint8); image[:,30:70]=255; c=FeatureConfig(size=64,pixels_per_cell=8); a=extract_features(image,c); b=extract_features(image,c); assert a.shape==b.shape and np.array_equal(a,b)
def test_letterbox_shape(): assert normalize_roi(np.zeros((20,40,3),dtype=np.uint8),FeatureConfig(size=64)).shape==(64,64,3)
