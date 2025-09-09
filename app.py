import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from langchain_openai import ChatOpenAI

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
serper_api_key = os.getenv("SERPER_API_KEY")

llm = ChatOpenAI(api_key=openai_api_key, model="gpt-4o")

search_tool = SerperDevTool(api_key=serper_api_key)

analista_fundamelista = Agent(
  role='Analista Fundamelista',
  goal='Analisar os fundamentos financeiros de BBAS3',
  backstory='Você é um analista financeiro Senior especializado em análise fundamentalista. Seu trabalho é avaliar o valor intrínseco das empresas com base em seus balanços, demonstrações de resultados e outros indicadores financeiros.',
  verbose=True,
  allow_delegation=False,
  tools=[search_tool]
)

analista_tecnico = Agent(
  role='Analista Técnico de Ações',
  goal='Analisar os padrões gráficos e indicadores técnicos de BBAS3',
  backstory='Você é um analista financeiro Senior especializado em análise de gráficos de ações. Seu trabalho é identificar padrões de preço e volume, além de utilizar indicadores t´ecnicos para prever movimentos futuros das ações.',
  verbose=True,
  allow_delegation=False,
  tools=[search_tool]
)

tarefa_fundamentalista = Task(
  description='Conduza uma análise fundamentalista completa da ação BBAS3. Avalie os balanços financeiros, demonstrações de resultados, fluxo de caixa, indicadores de rentabilidade, liquidez e endividamento.',
  expected_output='Relatório completo com avaliação dos fundamentos financeiros da BBAS3',
  agent=analista_fundamelista
)

tarefa_tecnica = Task(
  description='Conduza uma análise técnica completa da ação BBAS3. Avalie os padrões de gráficos, indicadores técnicos (Como medidas móveis, RSI, MACD) e identifique possíveis pontos de entrada e saída.',	
  expected_output='Relatório completo com avaliação técnica da BBAS3',
  agent=analista_tecnico
)

# instancie a equipe com um processo sequencial
equipe = Crew(
  agents=[analista_fundamelista, analista_tecnico],
  llm=llm,
  verbose=True,
  tasks=[tarefa_fundamentalista, tarefa_tecnica],
  process=Process.sequential
)

# Inicie a equipe
resultado = equipe.kickoff(inputs={"input": "BBAS3"})

print("#########")
print(resultado)