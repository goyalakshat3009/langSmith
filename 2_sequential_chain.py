from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGCHAIN_PROJECT']='Sequential LLM App'
os.environ["LANGCHAIN_TRACING_V2"] = "true"

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

parser = StrOutputParser()

# Sequential Chain
chain = prompt1 | model | parser | prompt2 | model | parser

config = {'tags':['llm app','report-gemeration','summerization'],'metadata': {'model':'openai/gpt-oss-120b','model_temp':0,'parser':'stroutputparser'}
}

result = chain.invoke({
    'topic': 'Unemployment in India'
},config=config)

print(result)
