import chromadb

client = chromadb.PersistentClient(path=r"E:\RAG_project\chroma_db_rag")
collections = client.list_collections()
print("当前所有集合：")
for coll in collections:
    print(f"  名称: {coll.name}, 文档数: {coll.count()}")

# import chromadb
#
# client = chromadb.PersistentClient(path=r"E:\RAG_project\chroma_db_rag")
# try:
#     client.delete_collection("wiki_collection")
#     print("已成功删除 wiki_collection 集合")
# except Exception as e:
#     print(f"删除失败（可能集合不存在）: {e}")