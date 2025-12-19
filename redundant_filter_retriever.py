from langchain.embeddings.base import Embeddings
from langchain.vectorstores.chroma import Chroma
from langchain.schema import BaseRetriever

class RedundantFilterRetriever(BaseRetriever):
    embeddings: Embeddings
    chrome: Chroma


    def get_relevant_documents(self, query):
       
       emb = self.embeddings.embed_query(query)

       return self.chrome.max_marginal_relevance_search_by_vector(
          emb,
          lambda_mult=0.8
      )
    
    async def aget_relevant_documents(self):
       return []