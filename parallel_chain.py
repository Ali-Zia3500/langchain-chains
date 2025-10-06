from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.runnable import RunnableParallel



load_dotenv()

model1 = ChatOpenAI()

model2 = ChatGoogleGenerativeAI(
    model = "gemeini-flash-1.5-pro"
)

prompt1 = PromptTemplate(
    template= 'Generate short and simple notes from the following text: \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template = 'Generate 5 short question answer from the following text : \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template = 'Merge the following notes and quiz into single document \n {notes} and {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model1 | parser,
    'quiz': prompt2 | model2 | parser
})

merge_chain = prompt3 | model2 | parser

chain = parallel_chain | merge_chain 


text = '''

'''

result = chain.invoke({'text':text})

print(result)

chain.get_graph().print_ascii()