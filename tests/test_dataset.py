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

def test_sharealike_eligible_noncommercial_excluded():
    data={"licenses":[{"id":5,"url":"https://creativecommons.org/licenses/by-sa/2.0/"},
                      {"id":2,"url":"https://creativecommons.org/licenses/by-nc/2.0/"}],
          "images":[{"id":1,"license":5,"width":100,"height":100},
                    {"id":2,"license":2,"width":100,"height":100}],
          "annotations":[{"image_id":i,"category_id":3,"bbox":[1,2,5,6],"iscrowd":0} for i in (1,2)]}
    assert select(data,1,0,42)[0][0]["id"]==1
    import pytest
    with pytest.raises(ValueError,match="Available eligible images: 1 positives"):
        select(data,2,0,42)
