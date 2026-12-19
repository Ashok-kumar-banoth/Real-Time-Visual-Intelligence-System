from trafficcv.prepare_coco import select

def test_filter_and_determinism():
    data={"licenses":[{"id":4,"name":"Attribution License","url":"http://creativecommons.org/licenses/by/2.0/"}],
          "images":[{"id":i,"license":4,"width":100,"height":100} for i in range(1,6)],
          "annotations":[{"image_id":1,"category_id":3,"bbox":[1,2,5,6],"iscrowd":0},
                         {"image_id":2,"category_id":1},
                         {"image_id":3,"category_id":3,"iscrowd":1},
                         {"image_id":4,"category_id":7}]}
    result=select(data,1,1,42)
    assert result==select(data,1,1,42)
    assert result[0][0]["id"]==1 and result[0][2][0]["box"]==[1,2,6,8]
    assert result[1][0]["id"] in (4,5)
