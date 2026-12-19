import numpy as np
from src.cv.rps_geometry import Box,intersection_over_union,non_max_suppression,square_box,yolo_to_box
def test_yolo_conversion(): assert yolo_to_box(.5,.5,.4,.2,100,200)==Box(30,80,70,120)
def test_square_box_stays_inside():
    box=square_box(Box(0,0,20,10),100,100,.1); assert box.x1>=0 and box.y1>=0 and box.x2<=100 and box.y2<=100
def test_iou_and_nms():
    a=Box(0,0,10,10);b=Box(1,1,11,11);c=Box(50,50,60,60); assert intersection_over_union(a,a)==1; assert non_max_suppression([a,b,c],[.9,.8,.7],.5)==[0,2]
