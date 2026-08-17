from collections import Counter

from rag_engine.config.config import K
from rag_engine.infrastructure.to_json_format import to_json
from rag_engine.retrieval.base import NodeBase
from rag_engine.retrieval.state import QueryGraphState
from rag_engine.infrastructure.logger import logger



class NodeRrf(NodeBase):
    """
    节点功能：Reciprocal Rank Fusion
    将多路召回的结果（向量、HyDE、Web）进行加权融合排序。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rrf"

    def process(self, state: QueryGraphState):
        hyde_embedding_chunks = state.get("hyde_embedding_chunks") or []
        embedding_chunks = state.get("embedding_chunks") or []
        if not hyde_embedding_chunks:
            logger.info("【node_rrf】hyde_embedding_chunks 为空，跳过该路召回")
        if not embedding_chunks:
            logger.info("【node_rrf】embedding_chunks 为空，跳过该路召回")

        weight_embedding = []
        if embedding_chunks:
            weight_embedding.append((embedding_chunks, 1))
        if hyde_embedding_chunks:
            weight_embedding.append((hyde_embedding_chunks, 1))

        if not weight_embedding:
            logger.info("【node_rrf】所有召回通道均为空，返回空结果")
            return {"rrf_chunks": []}



        scores = Counter()
        chunks_by_id = {}
        for chunks, weight in weight_embedding:
            for rank, chunk in enumerate(chunks, start=1):
                chunk_id = chunk["id"]
                chunks_by_id.setdefault(chunk_id, chunk)
                scores[chunk_id] += weight / (rank + K)

        rrf_chunks = [
            {
                **chunks_by_id[chunk_id],
                "score": score
            }
            for chunk_id,score in scores.most_common(10)
        ]

        return {
            "rrf_chunks": rrf_chunks
        }




if __name__ == '__main__':
    init_state = {
        "hyde_embedding_chunks":[
        {
            "id": 468210727671273976,
            "file_title": "hak180产品安全手册",
            "title": "## HAK 180 烫金机",
            "content": "## HAK 180 烫金机\n\n## HAK 180 烫金机\n\n产品安全手册（简体中文）\n\n感谢您购买 HAK 180 烫金机。\n\n在使用本设备之前，请先阅读本手册，包括所有预防措施。阅读本手册后，请妥善保管。\n\n有关使用本设备的更多信息，请参阅使用说明书，其可在兄弟 (中国)商业有限公司技术服务支持网站 http://www.95105369.com/Web/Manuals.aspx 上找到。建议您先通读使用说明书，再使用本设备。\n\n如需获得常见问题解答、故障排除和说明书，请访问\n\nhttp://www.95105369.com。\n\n对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，Brother 不承担任何责任。",
            "item_name": "HAK180烫金机",
            "score": 0.8601108193397522,
            "source": "local"
        },
        {
            "id": 468210727671273984,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n![警示图示：禁止触摸打印机内部灰色高温区域（170°C/338°F），操作前需等待冷却，避免烫伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/f3349cded08d6686a93d0a81b9a64ec1e50d9a82cbb88541b37027f085813a15.jpg)\n儎⑟ഴḽ䆜઀ᛞ࠽व䀜᪮儎⑟Ⲻ䇴༽䜞ԬȾ",
            "item_name": "HAK180烫金机",
            "score": 0.8542108535766602,
            "source": "local"
        },
        {
            "id": 468210727671273980,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n•\t请勿尝试自行维修本设备。打开或拆下盖子可能使您接触到危险电压点以及带来其他风险，并且可能使您的保修失效。对于所有维修事宜，请联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t请在以下环境使用本设备：温度保持在 10 °C 和 32 °C 之间，湿度保持在 20% 和 80% 之间，无冷凝。\n\n•\t请勿使本设备受到阳光直射、过热、接触明火、腐蚀性气体、湿气或灰尘。否则可能产生触电、短路或火灾的风险，从而导致损坏设备和/或导致设备无法运行。\n\n•\t请勿将设备放在加热器、空调、电风扇或水附近。",
            "item_name": "HAK180烫金机",
            "score": 0.8526548147201538,
            "source": "local"
        },
        {
            "id": 468210727671273977,
            "file_title": "hak180产品安全手册",
            "title": "## HAK 180 烫金机",
            "content": "## HAK 180 烫金机\n\n•\t对于保养、调整或维修事宜，请联系 Brother 呼叫中心或您当地的Brother 经销商。\n\n•\t如果本设备工作不正常或发生任何错误，请关闭本设备，拔下所有电缆，然后联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t本文档中提供的信息可能会随时更改，恕不另行通知。\n\n•\t严禁未经授权擅自复制或重制本文档的任何部分或全部内容。\n\n•\t请注意，对于使用通过本设备制作的产品造成的任何损坏或利润损失，或者故障、维修导致的数据消失或更改，或者第三方提出的任何索赔，我们不承担任何责任。",
            "item_name": "HAK180烫金机",
            "score": 0.8506799340248108,
            "source": "local"
        },
        {
            "id": 468210727671273995,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n## 设备\n\n如果遵守了操作说明进行操作，但是设备不能正确运行，请仅调整操作说明中涵盖的控制。错误调整其他控制可能导致损坏并且通常需要合格技术进行全面工作以将本设备恢复到正常操作。Brother不建议使用 Brother 正品烫金膜盒以外的其他品牌烫金膜盒。如果使用与本设备不兼容的耗材导致损坏本设备的任何零件，由此导致的任何维修可能不在保修范围内。\n",
            "item_name": "HAK180烫金机",
            "score": 0.837511420249939,
            "source": "local"
        },
        {
            "id": 468210727671273989,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n## 设备\n\n•\t将本设备放置在平整、水平且稳定的表面上（如桌面），避免震动和冲击。\n\n•\t将本设备放置在通风良好的环境中。\n\n•\t为了防止人员受伤，请谨慎操作，避免将手指放置在图中所示的区域中。\n\n![禁止将手指伸入打印机内部齿轮或滚轴区域，以防夹伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/c61a7f4e923881679f747508ae309c39dc221685344b068009256b1b3a40cc00.jpg)",
            "item_name": "HAK180烫金机",
            "score": 0.7265774607658386,
            "source": "local"
        },
        {
            "id": 468210727671273993,
            "file_title": "hak180产品安全手册",
            "title": "## 为设备选择一个安全的位置",
            "content": "## 为设备选择一个安全的位置\n\n![错误搬运方式（抓取进纸托盘和出纸盒）与正确搬运方式（双手托住设备底部两侧）对比示意图](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/cc5ee1ac24ebb2707d40dc7a234a8b243f55f5bf08fabc683859be6fdf096ffa.jpg)\n确保本设备的任何部位均未伸出设备所在的桌面或支架。特别是当本设备位于桌面、支架等边缘时，请勿让出纸盒打开。确保本设备位于平整、水平且稳定的表面上，避免震动。不遵守这些预防措施可能导致设备跌落，从而导致用户的人身伤害以及设备严重损坏。",
            "item_name": "HAK180烫金机",
            "score": 0.716127336025238,
            "source": "local"
        },
        {
            "id": 468210727671273990,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n![禁止将手指伸入设备进纸口或出纸口区域，以防夹伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/5067b2891ca4f761e2874921e0eb433aa742afbf38ca8dc509afecbf0aa6a6b5.jpg)",
            "item_name": "HAK180烫金机",
            "score": 0.7131476998329163,
            "source": "local"
        },
        {
            "id": 468210727671273975,
            "file_title": "hak180产品安全手册",
            "title": "No title",
            "content": "![HAK 180烫金机产品安全手册封面上的条形码](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/677a08ee041965bbbdb6b483d6c17d5aaa36a26b6dc96870a2019f0307b8616f.jpg)\nD01WD7001-00\n\nSCHN\n",
            "item_name": "HAK180烫金机",
            "score": 0.7114227414131165,
            "source": "local"
        },
        {
            "id": 468210727671273985,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n![一只手正在操作打开的设备内部，接触标有灰色标记的高温部件区域，提示存在烫伤风险。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/501bb8d2d681e4502d87badb15a68939eadfa086d309c3599f1c36b0bc559177.jpg)",
            "item_name": "HAK180烫金机",
            "score": 0.7110951542854309,
            "source": "local"
        }
    ],
        "embedding_chunks":[
        {
            "id": 468210727671273976,
            "file_title": "hak180产品安全手册",
            "title": "## HAK 180 烫金机",
            "content": "## HAK 180 烫金机\n\n## HAK 180 烫金机\n\n产品安全手册（简体中文）\n\n感谢您购买 HAK 180 烫金机。\n\n在使用本设备之前，请先阅读本手册，包括所有预防措施。阅读本手册后，请妥善保管。\n\n有关使用本设备的更多信息，请参阅使用说明书，其可在兄弟 (中国)商业有限公司技术服务支持网站 http://www.95105369.com/Web/Manuals.aspx 上找到。建议您先通读使用说明书，再使用本设备。\n\n如需获得常见问题解答、故障排除和说明书，请访问\n\nhttp://www.95105369.com。\n\n对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，Brother 不承担任何责任。",
            "item_name": "HAK180烫金机",
            "score": 0.8330503106117249,
            "source": "local"
        },
        {
            "id": 468210727671273977,
            "file_title": "hak180产品安全手册",
            "title": "## HAK 180 烫金机",
            "content": "## HAK 180 烫金机\n\n•\t对于保养、调整或维修事宜，请联系 Brother 呼叫中心或您当地的Brother 经销商。\n\n•\t如果本设备工作不正常或发生任何错误，请关闭本设备，拔下所有电缆，然后联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t本文档中提供的信息可能会随时更改，恕不另行通知。\n\n•\t严禁未经授权擅自复制或重制本文档的任何部分或全部内容。\n\n•\t请注意，对于使用通过本设备制作的产品造成的任何损坏或利润损失，或者故障、维修导致的数据消失或更改，或者第三方提出的任何索赔，我们不承担任何责任。",
            "item_name": "HAK180烫金机",
            "score": 0.8302781581878662,
            "source": "local"
        },
        {
            "id": 468210727671273980,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n•\t请勿尝试自行维修本设备。打开或拆下盖子可能使您接触到危险电压点以及带来其他风险，并且可能使您的保修失效。对于所有维修事宜，请联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t请在以下环境使用本设备：温度保持在 10 °C 和 32 °C 之间，湿度保持在 20% 和 80% 之间，无冷凝。\n\n•\t请勿使本设备受到阳光直射、过热、接触明火、腐蚀性气体、湿气或灰尘。否则可能产生触电、短路或火灾的风险，从而导致损坏设备和/或导致设备无法运行。\n\n•\t请勿将设备放在加热器、空调、电风扇或水附近。",
            "item_name": "HAK180烫金机",
            "score": 0.8246632814407349,
            "source": "local"
        },
        {
            "id": 468210727671273979,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n## 设备\n\n•\t请先阅读这本手册，再尝试操作本设备或尝试进行任何维护。不按照这些说明操作可能会提高发生人员受伤或财产损坏（包括火灾、触电、烧伤或窒息所致）的风险。对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，Brother 不承担任何责任。\n\n•\t请勿在未去除所有包装材料的情况下使用本设备，包括本设备内部的任何附加的包装材料。否则可能会产生火灾的风险。\n\n•\t请勿拆解本设备。拆解本设备可能会导致火灾或触电。",
            "item_name": "HAK180烫金机",
            "score": 0.8182597160339355,
            "source": "local"
        },
        {
            "id": 468210727671273995,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n## 设备\n\n如果遵守了操作说明进行操作，但是设备不能正确运行，请仅调整操作说明中涵盖的控制。错误调整其他控制可能导致损坏并且通常需要合格技术进行全面工作以将本设备恢复到正常操作。Brother不建议使用 Brother 正品烫金膜盒以外的其他品牌烫金膜盒。如果使用与本设备不兼容的耗材导致损坏本设备的任何零件，由此导致的任何维修可能不在保修范围内。\n",
            "item_name": "HAK180烫金机",
            "score": 0.8159154057502747,
            "source": "local"
        },
        {
            "id": 468210727671273984,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n![警示图示：禁止触摸打印机内部灰色高温区域（170°C/338°F），操作前需等待冷却，避免烫伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/f3349cded08d6686a93d0a81b9a64ec1e50d9a82cbb88541b37027f085813a15.jpg)\n儎⑟ഴḽ䆜઀ᛞ࠽व䀜᪮儎⑟Ⲻ䇴༽䜞ԬȾ",
            "item_name": "HAK180烫金机",
            "score": 0.806062638759613,
            "source": "local"
        },
        {
            "id": 468210727671273989,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n## 设备\n\n•\t将本设备放置在平整、水平且稳定的表面上（如桌面），避免震动和冲击。\n\n•\t将本设备放置在通风良好的环境中。\n\n•\t为了防止人员受伤，请谨慎操作，避免将手指放置在图中所示的区域中。\n\n![禁止将手指伸入打印机内部齿轮或滚轴区域，以防夹伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/c61a7f4e923881679f747508ae309c39dc221685344b068009256b1b3a40cc00.jpg)",
            "item_name": "HAK180烫金机",
            "score": 0.6971437335014343,
            "source": "local"
        },
        {
            "id": 468210727671273990,
            "file_title": "hak180产品安全手册",
            "title": "## 设备",
            "content": "## 设备\n\n![禁止将手指伸入设备进纸口或出纸口区域，以防夹伤。](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/5067b2891ca4f761e2874921e0eb433aa742afbf38ca8dc509afecbf0aa6a6b5.jpg)",
            "item_name": "HAK180烫金机",
            "score": 0.6916268467903137,
            "source": "local"
        },
        {
            "id": 468210727671273993,
            "file_title": "hak180产品安全手册",
            "title": "## 为设备选择一个安全的位置",
            "content": "## 为设备选择一个安全的位置\n\n![错误搬运方式（抓取进纸托盘和出纸盒）与正确搬运方式（双手托住设备底部两侧）对比示意图](http://192.168.10.77:9000/knowledge-base/T1-hak180产品安全手册/cc5ee1ac24ebb2707d40dc7a234a8b243f55f5bf08fabc683859be6fdf096ffa.jpg)\n确保本设备的任何部位均未伸出设备所在的桌面或支架。特别是当本设备位于桌面、支架等边缘时，请勿让出纸盒打开。确保本设备位于平整、水平且稳定的表面上，避免震动。不遵守这些预防措施可能导致设备跌落，从而导致用户的人身伤害以及设备严重损坏。",
            "item_name": "HAK180烫金机",
            "score": 0.6913202404975891,
            "source": "local"
        },
        {
            "id": 468210727671273987,
            "file_title": "hak180产品安全手册",
            "title": "## 电源线",
            "content": "## 电源线\n\n•\t请勿将本设备放置在会使得拉伸或拉紧电源线的位置，否则电源线可能会磨损或损坏。\n\n•\t始终确保插头已完全插入。如果电源线磨损或损坏，请勿使用设备或用手触摸电源线。如果拔出设备的电源插头，请勿触摸损坏 磨损的部分。\n\n•\t请勿让设备压在电源线上。\n\n•\t请勿在雷暴天气期间使用本设备。存在闪电导致触电的潜在风险。\n\n•\t请勿使用任何非指定的电缆。否则可能导致火灾或人员受伤。必须按照 正确安装。\n\n•\t请勿让任何金属硬件或任何类型的液体落在设备的电源插头上。否则可能导致触电或火灾。\n\n•\tBrother 强烈建议您不要使用任何类型的延长线。",
            "item_name": "HAK180烫金机",
            "score": 0.6893618106842041,
            "source": "local"
        }
    ]
    }
    node = NodeRrf()
    res = node(init_state)
    logger.info(to_json(res))