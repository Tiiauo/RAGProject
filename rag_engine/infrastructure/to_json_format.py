import json

from bson import ObjectId


class JSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        return super().default(obj)
def to_json(data):
    return json.dumps(data,ensure_ascii=False,indent=4,cls=JSONEncoder)