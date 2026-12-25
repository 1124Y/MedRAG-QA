from urllib.parse import quote

BAIDU = "https://baike.baidu.com/item/"


def extract_keywords(answer, source_nodes, max_items=3):
    keywords = []
    for n in source_nodes:
        node = getattr(n, "node", n)
        m = getattr(node, "metadata", None) or {}
        for d in str(m.get("related_diseases", "")).split(","):
            d = d.strip()
            if len(d) >= 2 and d not in keywords:
                keywords.append(d)
    for kw in list(keywords):
        if kw in answer:
            keywords.remove(kw)
            keywords.insert(0, kw)
    hit = [kw for kw in keywords if kw in answer]
    return (hit or keywords)[:max_items]


def resolve_articles(answer, source_nodes, max_links=3):
    """根据回答内容与命中条目，返回可点击的医学百科文章链接"""
    return [
        {
            "title": kw,
            "url": BAIDU + quote(kw),
            "source": "百度百科",
        }
        for kw in extract_keywords(answer, source_nodes, max_links)
    ]


if __name__ == "__&#8203;main__":
    print(resolve_articles("痔疮复发与便秘有关", []))
