from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatOpenAI()

prompt1 = PromptTemplate(
    template='Generate the detailed Report on topic: {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 line Summary from the following text : {text}',
    input_variables=['text']
)


parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser 

result = chain.invoke({'topic':'Unemployment in Pakistan'})

print(result)

chain.get_graph().print_ascii()