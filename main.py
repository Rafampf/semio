import logging

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("h5py").setLevel(logging.WARNING)
logging.getLogger("kivy").setLevel(logging.WARNING)

import webbrowser
from kivy.config import Config
Config.set('graphics', 'width', '300')
Config.set('graphics', 'height', '634')

import os
import sys
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.uix.image import Image
from kivy.properties import NumericProperty
from kivy.uix.button import Button
from random import shuffle
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.boxlayout import BoxLayout
from kivy.properties import ObjectProperty
from kivy.uix.dropdown import DropDown
from kivy.app import App
from kivy.clock import Clock
from kivy.lang import Builder
from kivy.uix.recycleview import RecycleView
from kivy.uix.textinput import TextInput
from kivy.uix.scatter import Scatter
from kivy.uix.floatlayout import FloatLayout
from kivy.properties import StringProperty
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from silence_tensorflow import silence_tensorflow
silence_tensorflow()

from keras.api.models import load_model
from functools import partial

def resource_path(relative_path: str) -> str:
    """
    Retorna o caminho absoluto do recurso, funcionando tanto em desenvolvimento
    quanto quando empacotado pelo PyInstaller (dentro do .exe).
    """
    try:
        # Quando rodando como .exe, o PyInstaller cria a pasta temporária em _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        # Quando rodando em modo normal (Python puro)
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


nltk.download('punkt')
lemmatizer = WordNetLemmatizer()



sm = ScreenManager()
Builder.load_file(resource_path("my.kv"))

pct1 = [['Arthur', '10 anos', '071103'], ['Meu nome é Arthur.', 'Oii!', 'Tenho 10 anos.', 'Desde que eu nasci sou de Recife',
        'Apareceu essas manchas roxas no meu corpo todo e minha gengiva ta sangrando.',
        'Tudo começou faz uns 5 dias.',
        'Eu tava bonzinho, ai do nada começou a aparecer essas manchas no meu corpo, mesmo sem ter pancada. E olhe que elas não coçam, não doem, mas também não melhoram por nada. Mais ou menos na mesma época meu nariz e minha gengiva começaram a sangrar, mas foi pouquinho.',
        'É espalhado no corpo todo, mas acho que na perna tem mais manchas.',
        'Paciente previamente hígido, iniciou há 5 dias com aparecimento de petéquias e equimoses espontâneas, principalmente em membros inferiores, além de epistaxe e sangramento gengival intermitente. Nega febre, artralgias, dor abdominal ou sinais de infecção ativa. Refere quadro gripal leve há cerca de 2 semanas.',
        'Fora isso que já falei para o senhor, não sinto mais nada.', 'Tudo normal',
        'Só tive esses sangramentos na gengiva e no nariz, mas fora isso tudo certo', 'Tudo normal',
        'Só tem essas manchinhas roxas, meio vermelhas no começo, depois ficam mais escuras. Algumas são tipo uns pontinhos, outras são maiores',
        'Tudo normal', 'Tudo normal', 'Tudo normal', 'Tudo normal', 'Tudo normal', 'Tudo normal',
        'Que eu saiba não tenho nenhuma doença, nunca tive sangramentos, nem nunca fiquei internado. Tive só uma gripezinha há 2 semanas, mas fiquei bom sem precisar tomar nada',
        'Minhas vacinas tão tudo em dia e eu não tomo nenhum remédio faz tempo',
        'Que eu saiba não tem nenhuma doença na família',
        'Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma.'],
        ['Geral: EGB, ativo, reativo, eupneico, normocorado, acianótico, anictérico\nNeurológico: ECG 15, PIFR, sem déficits focais\nOroscorpia: sangramento gengival discreto, sem hiperplasia gengival.',
        'RCR em 2T, BNF, S/SS, FC: 85 bpm; PA: 100 x 60 mmHg', 'MV+ em AHT, S/RA, FR: 18 irpm',
        'Plano, flácido, indolor a palpação, sem hepatoesplenomegalia ou massas palpáveis',
        'RHA+',
        'Pulsos cheios e simétricos, sem edemas\npetéquias e equimoses difusas em MMII e MMSS, sem lesões bolhosas ou necrose cutânea\nSem linfadenomegalia'],
        ['[b]Hemoglobina:[/b] 12,5 g/dL\n[b]VCM:[/b]  87 fL\n[b]HCM:[/b] 29 pg\n[b]RDW:[/b] 11%\n[b]Leucócitos:[/b] 6.800 µL\n[b]Segmentados:[/b] 62%\n[b]Bastões:[/b] 1%\n[b]Linfócitos:[/b] 26%\n[b]Monócitos:[/b] 7%\n[b]Eosinófilos:[/b]3\n[b]Basófilos:[/b] 1%\n[b]Plaquetas:[/b] 12.000 µL\n[b]Descrição:[/b] Hemácias normais.',
        '[b]Reticulócitos:[/b] 67.000\n[b]Mielograma:[/b] hiperplasia megacariocítica, ausência de blastos ou células neoplásicas\n[b]TP, TTPa, Fibrinogênio e D-dímero:[/b] normais\n[b]Ureia, Creatinina, TGO, TGP, Bilirrubinas, LDH, PCR e VSH:[/b] normais\n[b]Sorologias HIV, Hepatite B/C e EBV:[/b] negativas\n[b]Sorologia CMV IgM:[/b] negativa e [b]IgG:[/b] positiva\n[b]FAN:[/b] negativo\n[b]C3 e C4:[/b] normais\n[b]Anticorpos antiplaquetários:[/b] positivo',
         'Sem exames realizados', 'Sem exames realizados'],
        ['Púrpura Trombocitopênica Imune (PTI)', 'Leucemia linfoblástica aguda (LLA)',
        'Lúpus Eritematoso Sistêmico (LES)',
        '1. Púrpura Trombocitopênica Imune (PTI)\n2. Leucemia linfoblástica aguda (LLA)\n3. Lúpus Eritematoso Sistêmico (LES)'],
        ['Plano terapêutico'], ['modeloH1', 'baseH1', 'intentsH1.json']]
pct2 = [['José', '62 anos', '061000'],
        ["José.", "Olá!", "62 anos.", "Sou natural e procedente de Jaboatão dos Guararapes, Pernambuco.",
         "Tenho sentido muito cansaço e falta de ar até para pequenas coisas.", "Uns seis meses, e parece que está piorando.",
         "Primeiro apareceu essa fraqueza que vem piorando aos poucos, acompanhada de tontura e um cansaço. Essa falta de ar tem atrapalhado muito minhas atividades diárias, porque qualquer esforço piora tudo, mas o repouso ajuda um pouco. Ainda tem esse formigamento nos pés, que tem dificultado minha caminhada.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma.",
         "Paciente relata piora progressiva da fraqueza, tontura e palidez. Também apresenta glossite (língua lisa e avermelhada) e icterícia leve. Nega hemorragias recentes, mas refere episódios de diarreia crônica. Queixa de alterações neurológicas, com formigamento nos pés e perda de sensibilidade vibratória",
         "Perdi peso, tenho tontura, formigamento nos pés e às vezes diarreia.",
         "Perdi um pesinho, mas não sei dizer a quantidade. Febre eu não tive.",
         "Tou achando minha língua mais lisa e avermelhada.",
         "Meu coração e pulmão estão normais, mesmo com esse cansaço.", "Só estou me achando um pouco mais pálido.",
         "Tive uns episódios de diarréia, mas sem sangue ou muco nas fezes.",
         "Sem alterações no xixi ou região genital.", "Não tive nenhum linfonodo aumentado.",
         "Sem dor no corpo, nas articulações, nos músculos.",
         "Estou com esses formigamentos que diminuem um pouco minha sensibilidade e um pouco mais esquecido.",
         "Única doença que eu tenho é o diabetes, mas não preciso de insulina.",
         "Tomo merformina 2 vezes por dia há mais de 10 anos.",
         "Nunca fumei, mas meu mal é o álcool. Bebo meia garrafinha de Pitu por dia.",
         "Ninguém na minha família teve nenhuma doença.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGB, consciente, orientado, eupneico, hipocorado (+2/+4), acianótico, ictérico (+/4+). Presença de glossite e quelite angular\nNeurológico: Redução de sensibilidade vibratória em MMII.",
         "RCR em 2T, BNF, S/SS, FC: 100 bpm; PA: 130 x 80 mmHg",
         "MV+ em AHT, S/RA, FR: 18 irpm; Sat: 98% em AA.",
         "Plano, flácido, indolor a palpação, sem hepatoesplenomegalia ou massas palpáveis",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias"],
        ["[b]Hemoglobina g/dL:[/b] 7,8\n[b]VCM fL:[/b] 100\n[b]HCM pg:[/b] 30\n[b]RDW %:[/b] 18\n[b]Leucócitos uL:[/b] 3.500\n[b]Segmentados %:[/b] 62\n[b]Bastões (%):[/b] 1\n[b]Linfócitos (%):[/b] 26\n[b]Monócitos (%):[/b] 7\n[b]Eosinófilos (%):[/b] 3\n[b]Basófilos (%):[/b] 1\n[b]Plaquetas (uL):[/b] 120.000\n[b]Descrição:[/b] poiquilocitose; presença de neutrófilos hipersegmentados.",
         "[b]Reticulócitos:[/b] 50.000\n[b]Ferro:[/b] 20\n[b]Ferritina:[/b] 7\n[b]Saturação de transferrina:[/b] 4\n[b]Vitamina B12:[/b] 100\n[b]Ácido fólico:[/b] 2\n[b]Ur e Cr:[/b] Sem alterações\n[b]TGO e TGP:[/b] Sem alterações\n[b]PCR e VHS:[/b] Sem alterações",
         "Sem exames realizados", "Sem exames realizados"],
        ["Anemia carencial séc deficiência de B12, ácido fólico e ferro", "Anemia de doença crônica", "Deficiência de B12 séc a Metformina",
         "1. Anemia carencial séc deficiência de B12, ácido fólico e ferro.\n2. Anemia de doença crônica\n3. Deficiência de B12 séc a Metformina"],
        ["Plano Terapêutico"],
        ['modeloH2', 'baseH2', 'intentsH2.json']]
pct3 = [['Julia', '24 anos', '040807'],
        ["Meu nome é Júlia Santos Ribeiro.", "Oie!", "Tenho 24 anos.", "Sou mulher cis.",
         "Tenho fraqueza que foi piorando, cansaço fácil, dificuldade para andar e movimentos que não controlo direito.",
         "Começou faz uns cinco anos, primeiro com cansaço aos esforços e algumas tonturas.",
         "Foi piorando aos poucos, principalmente nos últimos dois anos, com mais dificuldade para andar e falar, e movimentos involuntários.",
         "A fraqueza é no corpo todo, mas sinto mais nas pernas. Os movimentos involuntários acontecem nos braços e pernas.",
         "Percebo que esforço físico piora bastante o cansaço e a fraqueza.",
         "Descansar ajuda um pouco, mas não resolve totalmente.",
         "Tenho tontura de vez em quando, alterações na fala, dificuldade para engolir de vez em quando e movimentos involuntários.",
         "Não tenho nenhuma doença conhecida e nunca tive nada grave.", "Não tomo nenhum medicamento regularmente.",
         "Nunca fiz cirurgia.", "Nunca precisei receber transfusão.",
         "Meu irmão mais velho tem sintomas parecidos, com anemia e problemas neurológicos progressivos.",
         "Sou estudante e não trabalho no momento.", "Moro com meus pais e meu irmão.",
         "Não fumo, bebo raramente e não faço exercício físico regularmente.", "Não, não tive febre nem suores noturnos.",
         "Não, meu peso está estável.", "Sim, sinto muito cansaço fácil e fraqueza progressiva.",
         "Não tenho falta de ar nem tosse.", "Não sinto palpitações nem dor no peito.",
         "Tenho dificuldade leve para engolir às vezes, mas não tenho dor abdominal nem outros sintomas.",
         "Não tenho sintomas urinários.", "Sim, tenho fraqueza, movimentos involuntários, dificuldade para andar, disartria e tontura ocasional.",
         "Tenho fraqueza muscular, mas não sinto dor ou inchaço nas articulações.",
         "Tenho palidez nas mucosas, mas não tenho manchas ou feridas.",
         "Tenho palidez e meu irmão tem anemia, mas não tive sangramentos.", "Não, não tenho esses sintomas.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGR, consciente, orientada, eupneica, hipocorada (+2/+4), acianótica, anictérica.\nNeurológico: Marcha instável, com movimentos coreiformes. Disartria.",
         "RCR em 2T, BNF, S/SS, FC: 94 bpm; PA: 120 x 70 mmHg.",
         "MV+ em AHT, S/RA, FR: 16 irpm; Sat: 97% em AA.",
         "Semigloboso, flácido, indolor a palpação, esplenomegalia leve",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias\nNeurológico: Reflexos tendinosos exaltados. Hipotonia muscular."],
        ["[b]Hemoglobina g/dL:[/b] 9,5\n[b]VCM fL:[/b] 85\n[b]HCM pg:[/b] 30\n[b]RDW %:[/b] 13\n[b]Leucócitos µL:[/b] 8.000\n[b]Segmentados %:[/b] 70\n[b]Bastões (%):[/b] 1\n[b]Linfócitos (%):[/b] 20\n[b]Monócitos (%):[/b] 5\n[b]Eosinófilos (%):[/b] 3\n[b]Basófilos (%):[/b] 1\n[b]Plaquetas (µL):[/b] 200.000\n[b]Descrição:[/b] Presença de acantócitos em esfregaço sanguíneo (25% das hemácias).",
         "[b]Bilirrubinas[/b] aumentadas às custas de indireta.\n[b]LDH[/b] aumentada.\n[b]Haptoglobina[/b] reduzida.",
         "[b]Eletroneuromiografia:[/b] sinais de neuropatia axonal.\n[b]Ressonância magnética de crânio:[/b] atrofia do corpo estriado.",
         "Sem exames realizados"],
        ["Acantocitose Hereditária", "Doença de Huntington", "Doença de McLeod",
         "1. Acantocitose Hereditária\n2. Doença de Huntington\n3. Doença de McLeod"],
        ["Plano Terapêutico"],
        ['modeloH3', 'baseH3', 'intentsH3.json']]
pct4 = [['Kleber', '32 anos', '122269'],
        ["Pode me chamar de Kleber.", "Olá, doutor!", "Tenho 32 anos.", "Sempre fui daqui de Recife",
         "Vim porque estou com urina escura pela manhã e muito cansaço.",
         "Começou há 6 meses e vem piorando desde então",
         "Meus episódios de urina escura acontecem principalmente ao despertar, de forma recorrente, sem dor ao urinar e sem sangue visível. Durante o restante do dia, a coloração costuma melhorar, mas esses episódios se repetem com frequência.",
         "Minha fadiga é intensa e progressiva, piorando nos últimos meses. Ela atrapalha minhas atividades do dia a dia, inclusive exercícios como corrida e crossfit. Além do cansaço, percebo palpitações ocasionais, palidez crescente e falta de ar leve quando faço esforço moderado.",
         "Paciente previamente saudável refere que há aproximadamente 6 meses vem apresentando episódios recorrentes de urina escura, principalmente pela manhã, associados a cansaço progressivo e palpitações esporádicas. Relata também que, nos últimos três meses, tem notado aumento da palidez cutânea, tontura ao se levantar e dor abdominal por vezes intensa sem relação com a alimentação. Negada febre, perda de peso ou sintomas infecciosos recentes.",
         "Além da urina escura e do cansaço, tenho dor abdominal intensa em alguns episódios, sem relação com alimentação. Também sinto tontura quando me levanto, cefaleia leve e notei uma perda de peso discreta, de cerca de 2 kg.",
         "Nego febre, infecções recentes ou perda de peso significativa. Apenas perdi cerca de 2 kg ao longo desses meses.",
         "Nunca tive doenças importantes nem passei por cirurgias. Até onde sei, sou previamente saudável.",
         "Na minha família não há relatos de doenças autoimunes ou hematológicas. Meus pais e irmãos são saudáveis, e não conheço casos relevantes de doenças hereditárias.",
         "Não sei informar exatamente sobre minhas vacinações. Não tenho certeza se estão todas atualizadas.",
         "Não fumo e não bebo. Não faço uso de drogas ilícitas. Tenho prática regular de atividade física, incluindo corrida e crossfit.",
         "Sou engenheiro, moro no Recife e meu trabalho não envolve exposição a produtos químicos, radiação ou riscos biológicos relevantes.",
         "Atualmente faço uso apenas de suplementos: ômega 3 e creatina. Não utilizo nenhuma medicação contínua além disso.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGB, consciente, orientado, eupneico, hipocorado (+2/+4), acianótico, anictérico.",
         "RCR em 2T, BNF, S/SS, FC: 100 bpm; PA: 120 x 80 mmHg.",
         "MV+ em AHT, S/RA, FR: 18 irpm; Sat: 98% em AA.",
         "Levemente distendido, dor difusa à palpação, principalmente em mesogástrio e flancos, sem sinais de irritação peritoneal. Fígado palpável a 2 cm do RCD.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias."],
        ["[b]Hemoglobina g/dL:[/b] 8,0\n[b]VCM fL:[/b] 102\n[b]HCM pg:[/b] 30\n[b]RDW %:[/b] 14\n[b]Leucócitos µL:[/b] 4.000\n[b]Segmentados %:[/b] 61\n[b]Bastões (%):[/b] 2\n[b]Linfócitos (%):[/b] 28\n[b]Monócitos (%):[/b] 5\n[b]Eosinófilos (%):[/b] 3\n[b]Basófilos (%):[/b] 1\n[b]Plaquetas (µL):[/b] 200.000\n[b]Descrição:[/b] Presença de hemácias macrocíticas.",
         "[b]Coombs Direto[/b] negativo\n[b]Bilirrubinas[/b] aumentadas às custas de indireta.\n[b]LDH[/b] aumentada.\n[b]TGO e TGP[/b] normais\n[b]Ur e Cr[/b] normais",
         "Sem exames realizados",
         "Sem exames realizados"],
        ["Anemia Hemolítica Sec a Hemoglobinúria Paroxística Clássica", "Anemia Megaloblástica", "Neoplasia Hepatobiliar",
         "1. Anemia Hemolítica Sec a Hemoglobinúria Paroxística Clássica\n2. Anemia Megaloblástica\n3. Neoplasia Hepatobiliar"],
        ["Plano Terapêutico"],
        ['modeloH4', 'baseH4', 'intentsH4.json']]
pct5 = [['Jorge', '47 anos', '081870'],
        ["Me chamo Jorge.", "Olá!", "47 anos.", "Nasci em Olinda, mas moro em Carpina, Pernambuco",
         "Procurei atendimento porque venho sentindo cansaço intenso, tontura frequente e palpitações há cerca de dois meses.",
         "Os sintomas começaram há cerca de dois meses e têm se mantido desde então, sem melhora significativa.",
         "Nos últimos meses tenho sentido uma fadiga intensa acompanhada de tontura e palpitações frequentes. Notei também que surgiram equimoses espontâneas nos membros, além de sangramentos como epistaxe e gengivorragia. Tenho dispneia mesmo em esforços leves, palidez progressiva e episódios ocasionais de urina escura. Além disso, perdi peso recentemente e apresento cefaleia e tontura quando me levanto. Esse conjunto de sintomas tem se tornado cada vez mais limitante no meu dia a dia.",
         "Percebi alguns episódios de urina mais escura, principalmente pela manhã, mas não chega a sair sangue visível.",
         "Tenho sentido um cansaço muito intenso, que me acompanha todos os dias. Até pequenas atividades, como andar distâncias curtas ou realizar tarefas do trabalho, me deixam exausto. Essa fadiga vem piorando desde que começou há cerca de dois meses.",
         "Sinto uma tontura frequente, especialmente quando me levanto ou faço algum esforço físico. Ela não chega a me derrubar, mas causa bastante desconforto e insegurança.",
         "De vez em quando sinto o coração acelerar de forma desconfortável. Não é o tempo todo, mas nos últimos dois meses essas palpitações têm sido mais frequentes, principalmente durante os esforços.",
         "Tenho apresentado manchas roxas pelo corpo, principalmente nas pernas, sem nenhum trauma. Além disso, tenho tido sangramentos nasais quase todos os dias nas últimas duas semanas e às vezes minhas gengivas também sangram.",
         "Paciente relata quadro de fadiga intensa, tontura e palpitações há aproximadamente dois meses. Refere equimoses espontâneas nos membros inferiores e epistaxe frequente nos últimos 15 dias. Nega febre. Refere dispneia aos pequenos esforços e palidez progressiva.",
         "Além da fadiga, tontura e palpitações, tenho notado palidez progressiva, falta de ar até em pequenos esforços, manchas roxas na pele sem motivo, sangramento pelo nariz quase diário e, em algumas vezes, sangramento nas gengivas. Também perdi cerca de 3 quilos nesses últimos meses.",
         "Não tive febre, não apresentei sintomas de infecção recente, não tive náuseas, vômitos ou alterações intestinais. Também não sinto dor no peito.",
         "Tenho hipertensão arterial há alguns anos, faço uso regular de medicação. Nunca passei por cirurgias e não tenho outras doenças conhecidas.",
         "Na minha família não há casos conhecidos de doenças do sangue ou sangramentos. Tenho parentes com pressão alta, mas nada além disso.",
         "Não sei informar ao certo meu histórico de vacinação.",
         "Não fumo, não bebo e não uso drogas. Minha rotina envolve trabalho no campo, mas não pratico exercícios físicos estruturados fora do trabalho.",
         "Sou agricultor, trabalho há mais de 20 anos aplicando agrotóxicos e outros produtos químicos na lavoura, muitas vezes sem usar equipamentos de proteção adequados, como luvas ou máscara.",
         "Uso diariamente Losartana 100mg para controle da pressão arterial. Não faço uso de suplementos nem de outras medicações.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGR, consciente, orientado, eupneico, hipocorado (+3/+4), acianótico, anictérico.",
         "RCR em 2T, BNF, S/SS, FC: 105 bpm; PA: 110 x 80 mmHg.",
         "MV+ em AHT, S/RA, FR: 18 irpm; Sat: 98% em AA.",
         "Globoso, flácido, indolor a palpação, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias.\nPresença de múltiplas equimoses em MMII e MMSS"],
        ["[b]Hemoglobina g/dL:[/b] 5,6\n[b]VCM fL:[/b] 94\n[b]HCM pg:[/b] 30\n[b]RDW %:[/b] 12\n[b]Leucócitos µL:[/b] 1.800\n[b]Segmentados %:[/b] 58\n[b]Bastões (%):[/b] 1\n[b]Linfócitos (%):[/b] 35\n[b]Monócitos (%):[/b] 3\n[b]Eosinófilos (%):[/b] 2\n[b]Basófilos (%):[/b] 1\n[b]Plaquetas (µL):[/b] 42.000\n[b]Descrição:[/b] sem comentários.",
         "[b]Reticulócitos:[/b] 0,2%\n[b]Coombs Direto[/b] negativo\n[b]Bilirrubinas[/b] normais\n[b]LDH[/b] normal\n[b]TGO e TGP[/b] normais\n[b]Ur e Cr[/b] normais",
         "Sem exames realizados",
         "Sem exames realizados"],
        ["Anemia Aplásica Adquirida", "Síndrome Mielodisplásica", "Leucemia Mieloide Aguda",
         "1. Anemia Aplásica Adquirida\n2. Síndrome Mielodisplásica\n3. Leucemia Mieloide Aguda"],
        ["Plano Terapêutico"],
        ['modeloH5', 'baseH5', 'intentsH5.json']]
pct6 = [['Icaro', '23 anos', '072225'],
        ["Olá! Sou uma IA em treinamento. Considere os seguintes dados para prosseguir com a consulta: ID: Jovem trans masculino, 23 anos, em terapia hormonal com testosterona há 2 anos. QPD: Relata aumento progressivo de sangramento transvaginal nas últimas semanas, mesmo com supressão menstrual prévia. IS: Apresenta fadiga, palidez e episódios de epistaxe. Nega febre, perda de peso ou sudorese noturna.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGR, consciente, orientado, eupneico, hipocorado (+2/+4), acianótico, anictérico.\nPresença de sangramento vaginal moderado",
         "RCR em 2T, BNF, S/SS, FC: 98 bpm; PA: 120 x 80 mmHg.",
         "MV+ em AHT, S/RA, FR: 20 irpm; Sat: 96% em AA.",
         "Semigloboso, flácido, indolor a palpação, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias.\nPresença de petéquias em MMII"],
        ["[b]Hemoglobina g/dL:[/b] 7,8\n[b]VCM fL:[/b] 90\n[b]HCM pg:[/b] 31\n[b]RDW %:[/b] 14\n[b]Leucócitos µL:[/b] 15.200\n[b]Plaquetas (µL):[/b] 18.000\n[b]Descrição:[/b] presença de blastos",
         "[b]TP e TTPA[/b] prolongados\n[b]Fibrinogênio[/b] baixo\n[b]Dímero-D[/b] elevado\n[b]LH e FSH[/b] supressos\n[b]Testosterona total[/b] adequada para terapia hormonal\n[b]Estradiol[/b] baixo, compatível com terapia hormonal",
         "[b]USG pélvica:[/b] endométrio fino e sem massas suspeitas",
         "[b]Mielograma:[/b] infiltrada com promielócitos e blastos\n[b]Imunofenotipagem:[/b] expressão de CD33, CD13 e CD117\n[b]Citogenética:[/b] t(15;17) presente\n[b]Biologia molecular:[/b] rearranjo PML/RARa presente"],
        ["Leucemia Promielocítica Aguda", "Púrpura Trombocitopênica Imune", "Câncer de colo de útero",
         "1. Leucemia Promielocítica Aguda\n2. Púrpura Trombocitopênica Imune\n3. Câncer de colo de útero"],
        ["Plano Terapêutico"],
        ['modeloH6', 'baseH6', 'intentsH6.json']]
pct7 = [['Antonio', '42 anos', '122503'],
        ["Olá! Sou uma IA em treinamento. Considere os seguintes dados para prosseguir com a consulta: ID: Paciente do sexo masculino, 42 anos. QPD: Dormência persistente em ambas as mãos há 8 meses. HDA: Paciente refere quadro de dormência progressiva nas mãos, associada a discreta fraqueza muscular distal nos membros superiores. Antecedentes: Sem dados registrados. IS: Nega dor intensa, mas relata sensação de 'formigamento' constante. Apresenta fadiga e discreta perda de peso não intencional nos últimos seis meses.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGB, consciente, orientado, eupneico, normocorado, acianótico, anictérico.\nNeurológico: Polineuropatia sensitivo-motora incipiente, predominando em membros superiores, com reflexos tendinosos reduzidos.\nPresença de hiperpigmentação cutânea difusa\nSinais de hipogonadismo",
         "RCR em 2T, BNF, S/SS, FC: 74 bpm; PA: 130 x 80 mmHg.",
         "MV+ em AHT, S/RA, FR: 14 irpm; Sat: 99% em AA.",
         "Globoso, flácido, indolor a palpação, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias."],
        ["[b]Hb g/dL:[/b] 14,5\n[b]VCM fL:[/b] 90\n[b]HCM pg:[/b] 31\n[b]RDW %:[/b] 14\n[b]Leucócitos µL:[/b] 8.200\n[b]Segmentados %:[/b] 71\n[b]Bastões (%):[/b] 1\n[b]Linfócitos (%):[/b] 23\n[b]Monócitos (%):[/b] 2\n[b]Eosinófilos (%):[/b] 1\n[b]Basófilos (%):[/b] 2\n[b]Plaquetas (µL):[/b] 550.000\n[b]Descrição:[/b] sem dados registrados.",
         "[b]Glicemia em jejum[/b] normal\n[b]Hemoglobina glicada[/b] normal\n[b]Dosagem de VEGF[/b] elevada",
         "[b]Eletromiografia[/b] ecidência de neuropatia sensitivo-motora desmielinizante\n[b]TC de tórax e abdome[/b]: ausência de linfonodomegalia significativa",
         "[b]Proteinograma:[/b] padrão de paraproteinemia com elevação de IgG lambda\n[b]Biópsia de medula óssea:[/b] presença de discreta infiltração plasmocitária"],
        ["Síndrome POEMS", "Neuropatia Diabética", "Síndrome de Guillain-Barré",
         "1. Síndrome POEMS\n2. Neuropatia Diabética\n3. Síndrome de Guillain-Barré"],
        ["Plano Terapêutico"],
        ['modeloH6', 'baseH6', 'intentsH6.json']]
pct8 = [['Mateus', '34 anos', '051924'],
        ["Olá! Sou uma IA em treinamento. Considere os seguintes dados para prosseguir com a consulta: ID: M.C.F., 34 anos, masculino, solteiro, natural e procedente de São Paulo - SP, auxiliar de serviços gerais. QPD e HDA: Paciente procurou o serviço de saúde com queixa de aumento progressivo de linfonodos cervicais há aproximadamente 3 semanas, associado a febre vespertina, "
         "sudorese noturna intensa e perda ponderal de 8 kg no último mês. Relata também cansaço fácil e episódios esporádicos de tosse seca. Devido as essas queixas, foi atendido no PSF e solicitados exames gerais e teste rápido para HIV, que foi positivo, confirmado por sorologia. Ainda não iniciou tratamento antirretroviral (TARV). Nega comorbidades conhecidas. Não faz uso regular de medicações. "
         "Nega uso de drogas injetáveis. Relata múltiplos parceiros sexuais, sem uso consistente de preservativos. IS: Sistêmico: Febre vespertina e sudorese noturna há cerca de 3 semanas. Perda ponderal importante (aproximadamente 8 kg no último mês). Astenia, adinamia e anorexia. Relata sensação de mal-estar geral. Calafrios esporádicos, principalmente à noite. Respiratório: Tosse seca intermitente, "
         "sem produção de escarro. Nega dispneia aos esforços leves, mas refere cansaço fácil. Nega dor torácica, hemoptise ou sibilância. Nega exposição prévia conhecida a tuberculose, mas relata ter contato frequente com pessoas em aglomerações no ambiente de trabalho. Nega demais queixas.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGR, emagrecido, consciente, orientado, eupneico, hipocorado (+2/+4), acianótico, anictérico, Tax 37,8º.",
         "RCR em 2T, BNF, S/SS, FC: 96 bpm; PA: 110 x 70 mmHg.",
         "MV+ em AHT, S/RA, FR: 20 irpm; Sat: 98% em AA.",
         "Plano, flácido, indolor a palpação, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas.\nPresença de múltiplas adenomegalias cervicais, supraclaviculares e axilares, móveis, algumas dolorosas à palpação, outras endurecidas e aderidas a planos profundos, com cerca de 2 a 3 cm."],
        ["[b]Hb g/dL:[/b] 9,1\n[b]Ht (%):[/b] 28\n[b]Leucócitos µL:[/b] 4.200\n[b]Linfócitos (%):[/b] 18\n[b]Plaquetas (µL):[/b] 180.000",
         "[b]VHS:[/b] 98\n[b]PCR:[/b] 47",
         "[b]USG cervical:[/b] múltiplos linfonodos aumentados, com perda da arquitetura normal, alguns com necrose central.\n[b]RX de tórax:[/b] infiltrado micronodular difuso em ambos os pulmões, discreto aumento de hilo pulmonar esquerdo.",
         "[b]Sorologia para HIV:[/b] positiva (confirmada por Western Blot)\n[b]Carga viral:[/b] 380.000 cópias/mL\n[b]CD4:[/b] 110 células/mm³\n[b]PPD:[/b] não realizado até o momento\n[b]Baciloscopia de escarro:[/b] em andamento"],
        ["Linfoma não Hodgkin associado ao HIV", "Tuberculose ganglionar", "Linfadenopatia generalizada por infecção viral oportunista",
         "1. Linfoma não Hodgkin associado ao HIV\n2. Tuberculose ganglionar\n3. Linfadenopatia generalizada por infecção viral oportunista"],
        ["Plano Terapêutico"],
        ['modeloH6', 'baseH6', 'intentsH6.json']]
pct9 = [['Marta', '45 anos', '051540'],
        ["Olá! Sou uma IA em treinamento. Considere os seguintes dados para prosseguir com a consulta: ID: MCS, mulher, 45 anos, do Lar, natural e procedente de Recife. QPD: Pico febril durante a transfusão do concentrado de hemácias. HDA: Paciente obesa com sangramento uterino anormal por miomatose uterina apresentou pico febril isolado associado a tremores e calafrios durante a transfusão do concentrado de hemácias (infusão de metade da bolsa). "
         "Paciente negava história prévia de febre ou estar em vigência de quadro infeccioso. O quadro regrediu com a suspensão da transfusão e uso de antitérmico e não houve novos picos febris. Antecedentes: Hipertensão arterial sistêmica pessoal e familiar. Nega transfusões prévias. IS: Sem outros comemorativos.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGB, consciente, orientada, eupneica, hipocorada (+2/+4), acianótica, anictérica, Tax 38º.",
         "RCR em 2T, BNF, com sopro pansistólico, FC: 90 bpm; PA: 120 x 80 mmHg.",
         "MV+ em AHT, S/RA, FR: 20 irpm; Sat: 92% em AA.",
         "Globoso, depressível, doloroso a palpação em baixo ventre, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias."],
        ["[b]Hemoglobina g/dL:[/b] 7\n[b]VCM fL:[/b] 60\n[b]HCM pg:[/b] 25\n[b]RDW %:[/b] 16\n[b]Leucócitos µL:[/b] 6.000\n[b]Segmentados %:[/b] 70\n[b]Bastões (%):[/b] 0\n[b]Linfócitos (%):[/b] 17\n[b]Monócitos (%):[/b] 5\n[b]Eosinófilos (%):[/b] 3\n[b]Basófilos (%):[/b] 0\n[b]Plaquetas (µL):[/b] 150.000\n[b]Descrição:[/b] microcitose, hipocromia e anisocitose.",
         "[b]Reticulócitos:[/b] 0,5%\n[b]Bilirrubina Total:[/b] 1\n[b]Bilirrubina direta:[/b] 0,5\n[b]Bilirrubina indireta:[/b] 0,5\n[b]LDH:[/b] 200",
         "[b]USG endovaginal:[/b] útero de volume aumentado (volume uterino= 150cm3) com imagens sugestivas de miomas submucosos sendo o maior medindo 3cm.",
         "Sem exames realizados"],
        ["Reação Febril Não Hemolítica", "Reação Hemolítica Aguda Imunológica", "Contaminação Bacteriana",
         "1. Reação Febril Não Hemolítica\n2. Reação Hemolítica Aguda Imunológica\n3. Contaminação Bacteriana"],
        ["Plano Terapêutico"],
        ['modeloH6', 'baseH6', 'intentsH6.json']]
pct10 = [['João', '75 anos', '082025'],
        ["Olá! Sou uma IA em treinamento. Considere os seguintes dados para prosseguir com a consulta: ID: JGS, homem, 75 anos, aposentado e procedente de Recife. QPD: Dispneia súbita durante a transfusão de concentrado de hemácias. HDA: Paciente com diagnóstico de síndrome mielodisplásica apresentou dispneia súbita durante a transfusão da segunda bolsa de concentrado de hemácias. Paciente apresentava anemia sintomática e o médico assistente prescreveu transfusão de duas bolsas de concentrado de hemácias,"
         " sendo “uma seguida da outra”, sem reavaliar o paciente após a transfusão do primeiro concentrado de hemácias. Paciente estava fazendo a transfusão com decúbito dorsal baixo e o quadro melhorou com a suspensão da transfusão, decúbito dorsal elevado, suporte de oxigênio pelo cateter (2L/min) e uso de diurético. Antecedentes: Cardiopatia isquêmica com insuficiência cardíaca leve e doença renal crônica sem necessidade de hemodiálise. IS: Sem outros comemorativos.",
         "Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma."],
        ["Geral: EGDecaído, consciente, orientado, dispneico (+2/+4), hipocorado (+3/+4), acianótico, anictérico.",
         "RCR em 2T, bulhas hipofonéticas, S/SS, FC: 90 bpm; PA: 160 x 70 mmHg.",
         "MV+ em AHT, com crepitações finas em base de AHT, FR: 25 irpm; Sat: 85% em AA.",
         "Semigloboso, depressível, indolor a palpação, sem visceromegalias, sem sinais de irritação peritoneal.",
         "RHA+",
         "Pulsos cheios e simétricos, sem edemas, sem linfonodomegalias."],
        ["[b]Hemoglobina g/dL:[/b] 6,0\n[b]VCM fL:[/b] 105\n[b]HCM pg:[/b] 30\n[b]RDW %:[/b] 15\n[b]Leucócitos µL:[/b] 5.000\n[b]Segmentados %:[/b] 70\n[b]Bastões (%):[/b] 0\n[b]Linfócitos (%):[/b] 20\n[b]Monócitos (%):[/b] 5\n[b]Eosinófilos (%):[/b] 5\n[b]Basófilos (%):[/b] 0\n[b]Plaquetas (µL):[/b] 120.000\n[b]Descrição:[/b] macrocitose com raros ovalócitos.",
         "[b]Reticulócitos:[/b] 0,5%",
         "Sem exames realizados",
         "Sem exames realizados"],
        ["Sobrecarga Circulatória (TACO)", "Lesão Aguda Relacionada a Transfusão (TRALI)", "Reação Alérgica Grave",
         "1. Sobrecarga Circulatória (TACO)\n2. Lesão Aguda Relacionada a Transfusão (TRALI)\n3. Reação Alérgica Grave"],
        ["Plano Terapêutico"],
        ['modeloH6', 'baseH6', 'intentsH6.json']]




lista_pct = [0, "pct1", "pct2", "pct3", "pct4", "pct5", "pct6", "pct7", "pct8", "pct9", "pct10"]

pacientes = [0, pct1, pct2, pct3, pct4, pct5, pct6, pct7, pct8, pct9, pct10]

pacienteatual = [pacientes[1], "pct1.jpg"]

respondido = []

resposta_mostrada = em_partida = False


# Função para carregar modelo, palavras e classes
def carregar_modelo(nome_modelo, nome_base):
    modelo = load_model(resource_path(f'{nome_modelo}.keras'))
    palavras = pickle.load(open(resource_path(f'{nome_base}_words.pkl'), 'rb'))
    classes = pickle.load(open(resource_path(f'{nome_base}_classes.pkl'), 'rb'))
    return modelo, palavras, classes


# Função para transformar uma frase em 'bag of words'
def bag_of_words(frase, palavras):
    frase_palavras = nltk.word_tokenize(frase.lower())
    frase_palavras = [lemmatizer.lemmatize(p) for p in frase_palavras]
    bag = [1 if w in frase_palavras else 0 for w in palavras]
    return np.array(bag)


# Função para prever a classe da frase e responder
def responder(frase, modelo, palavras, classes, intents_path):
    bow = bag_of_words(frase, palavras)
    resultado = modelo.predict(np.array([bow]), verbose=0)[0]
    probabilidade = max(resultado)
    indice = np.argmax(resultado)

    if probabilidade > 0.8:
        tag = classes[indice]

        with open(resource_path(intents_path), encoding='utf-8') as file:
            intents = json.load(file)

        for intent in intents['intents']:
            if intent['tag'] == tag:
                respondido.append(int(intent['responses'][0]))
                return pacienteatual[0][1][int(intent['responses'][0])]
    return 'Não entendi. Tente uma pergunta mais direcionada ao caso, ou pergunte de outra forma.'


modelo1, palavras1, classes1 = carregar_modelo('modelo0', 'base0')
modelo2, palavras2, classes2 = carregar_modelo('modeloH1', 'baseH1')


class FotoFloatLayout(FloatLayout):
    source = ObjectProperty()
    pass


class ImageButton(ButtonBehavior, Image):
    pass


class RoundedButton(Button):
    r = NumericProperty()
    pass


class RoundedBotButton(Button):
    r = NumericProperty()
    pass


class CustomScatter(Scatter):
    posinicial = []
    listahip = []

    def on_touch_down(self, touch):
        if len(self.posinicial) < 3:
            self.posinicial.append(int(self.y))
        super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if touch.grab_current is self:
            top = sm.get_screen("resp").ids.paihip.top
            bottom = sm.get_screen("resp").ids.paihip.y
            if self.top > top:
                self.top = top - top / 100
                return
            if self.y < bottom:
                self.y = bottom + top / 100
                return
        super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            top = sm.get_screen("resp").ids.paihip.top
            bottom = sm.get_screen("resp").ids.paihip.y
            if self.top > top:
                self.top = top - top / 100
                return
            if self.y < bottom:
                self.y = bottom + top / 100
                return
            for hip in sm.get_screen("resp").ids.paihip.children:
                self.listahip.append([hip, int(hip.y)])
            nomes_ordenados = [nome for nome, _ in sorted(self.listahip, key=lambda x: x[1])]
            valores_ordenados = sorted(self.posinicial)
            resultado = list(zip(nomes_ordenados, valores_ordenados))
            for r in resultado:
                r[0].y = r[1]
            self.listahip.clear()
        super().on_touch_up(touch)

    def transform_with_touch(self, touch):
        top = sm.get_screen("resp").ids.limitesup
        bottom = sm.get_screen("resp").ids.limiteinf

        if self.collide_widget(top):
            if touch.dy >= 0:
                return

        if self.collide_widget(bottom):
            if touch.dy <= 0:
                return
        return super().transform_with_touch(touch)


class CapitalInput(TextInput):
    def __init__(self, **kwargs):
        self.new_line = False
        super().__init__(**kwargs)

    def insert_text(self, substring, from_undo=False):
        if self.cursor_col == 0:
            self.new_line = True
        if self.new_line and substring.isspace():
            new_text = substring
        elif self.new_line and not substring.isspace():
            new_text = substring.upper()
            self.new_line = False
        else:
            new_text = substring
        return super().insert_text(new_text, from_undo=from_undo)


class ScrollerPage(RecycleView):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data = [{"text": str(x)} for x in range(20)]


class Inicio(Screen):
    pass


class Niveis(Screen):
    def on_enter(self, *args):
        global resposta_mostrada, em_partida
        self.ids.gradelvl.clear_widgets()
        self.criar_niveis(50)
        resposta_mostrada = em_partida = False
        self.ids.carregando.color = (0, 0, 0, 0)

    def criar_niveis(self, numero):
        for i in range(numero):
            if i + 1 <= len(pacientes[1:]):
                button = ImageButton(source="pct" + str(i + 1) + ".jpg", height=self.height / 3, allow_stretch=True,
                                     keep_ratio=False, on_release=partial(self.ajustar_lvl, i))
            else:
                button = Button(disabled=True, background_disabled_normal="branco.png", text="Em breve",
                                background_color=(.5, .5, .5, 1), font_size=self.height / 45, height=self.height / 3)
            self.ids.gradelvl.add_widget(button)

    def ajustar_lvl(self, i, *args):
        global pacienteatual
        if len(pacientes) > i + 1:
            pacienteatual = [pacientes[i + 1], "pct" + str(i + 1) + ".jpg"]
        nome = pacienteatual[0][0][0]
        idade = pacienteatual[0][0][1]
        prontuario = "Prontuário: " + str(pacienteatual[0][0][2])
        self.add_widget(self.ids.fichapaciente)
        self.ids.imgficha.source = pacienteatual[1]
        self.ids.nomeficha.text = nome
        self.ids.idadeficha.text = idade
        self.ids.prontuarioficha.text = prontuario


class Anamnese(Screen):
    def on_pre_enter(self, *args):
        global respondido
        if not em_partida and not resposta_mostrada:
            respondido = []
            self.maior_tam = [1]
            self.maior_tam_bot = [1]
            self.ids.dialogo.text = "autodestruição"
            self.add_new_widget()
            self.ids.paciente.source = pacienteatual[1]
            self.ids.pacienteampliado.source = pacienteatual[1]

    def tamanho_msg(self, *time):
        larg_texto = max(self.maior_tam) / self.width
        tms = [larg_texto, 0.96 - larg_texto, larg_texto + 0.04]
        label = RoundedButton(text=self.ids.dialogo.text.strip(), size_hint=(tms[2], None), height=100,
                              text_size=(self.width * tms[0], None), halign='left',
                              background_color=(37 / 256, 211 / 256, 102 / 256, 0), r=self.width / 30,
                              background_normal="branco.png", background_down="branco.png", color=(0, 0, 0, 1))
        mensagem = BoxLayout(size_hint=(1, None), height=50)
        batata = Button(size_hint=(tms[1], None), background_normal="branco.png", background_down="branco.png",
                        background_color=(0, 0, 0, 0), height=1)
        self.ids.box.add_widget(mensagem)
        self.ids.box.children[0].add_widget(batata)
        self.ids.box.children[0].add_widget(label)
        self.message = self.ids.dialogo.text
        self.ids.dialogo.text = ""
        self.ids.dialogo.focus = True
        if self.ids.box.children[0].children[0].text == "autodestruição":
            self.ids.box.clear_widgets()
            return
        Clock.schedule_once(self.aumentar, 0)
        Clock.schedule_once(self.add_resposta, 0.8)

    def add_new_widget(self):
        if self.ids.dialogo.text.strip():
            self.maior_tam = [1]
            for x in self.ids.dialogo._lines_labels:
                self.maior_tam.append(x.size[0])
            Clock.schedule_once(self.tamanho_msg, 0)

    def add_resposta(self, time):
        modelo, palavras, classe = carregar_modelo(pacienteatual[0][-1][0], pacienteatual[0][-1][1])
        self.res = responder(self.message, modelo, palavras, classe, pacienteatual[0][-1][2])
        self.maior_tam_bot = [1]
        self.ids.res_bot.text = str(self.res)
        for x in self.ids.res_bot._lines_labels:
            self.maior_tam_bot.append(x.size[0])
        Clock.schedule_once(self.tamanho_msg_bot, 0)

    def tamanho_msg_bot(self, *args):
        larg_texto = max(self.maior_tam_bot) / self.width
        tms = [larg_texto, 0.96 - larg_texto, larg_texto + 0.04]
        self.ids.box.add_widget(BoxLayout(size_hint=(1, None), height=self.height / 100))
        vp_height = self.ids.scroll.viewport_size[1]
        sv_height = self.ids.scroll.height
        modelo, palavras, classe = carregar_modelo(pacienteatual[0][-1][0], pacienteatual[0][-1][1])
        self.res = responder(self.message, modelo, palavras, classe, pacienteatual[0][-1][2])
        label = RoundedBotButton(text=str(self.res), size_hint=(tms[2], None), height=50,
                                 text_size=(self.width * tms[0], None), r=self.width / 30,
                                 background_color=(.85, .85, .85, 0), background_normal="branco.png",
                                 background_down="branco.png", color=(0, 0, 0, 1))
        mensagem = BoxLayout(orientation="horizontal", size_hint=(1, None), height=50)
        batata = Button(size_hint=(tms[1], None), background_normal="branco.png", background_down="branco.png",
                        background_color=(0, 0, 0, 0), height=1)
        self.ids.box.add_widget(mensagem)
        self.ids.box.children[0].add_widget(label)
        self.ids.box.children[0].add_widget(batata)
        Clock.schedule_once(self.aumentar_bot, 0)
        if vp_height * 1.2 >= sv_height:
            self.ids.scroll.scroll_y = 0

    def aumentar(self, time):
        texto = self.ids.box.children[0].children[0]
        texto.height = texto.texture_size[1] + self.height / 50
        self.ids.box.children[0].height = texto.height

    def aumentar_bot(self, time):
        texto = self.ids.box.children[0].children[1]
        texto.height = texto.texture_size[1] + self.height / 50
        self.ids.box.children[0].height = texto.height
        self.ids.box.add_widget(BoxLayout(size_hint=(1, None), height=self.height / 100))

    def abrelista(self):
        self.add_widget(self.ids.checklist)
        self.ids.clnome.strikethrough = True if 0 in respondido else False
        self.ids.clidade.strikethrough = True if 2 in respondido else False
        self.ids.clqueixa.strikethrough = True if 4 in respondido else False
        self.ids.clinicio.strikethrough = True if 5 in respondido else False
        self.ids.clis.strikethrough = False if all(num not in respondido for num in range(9, 19)) else True
        self.ids.cldetalhes.strikethrough = True if 6 in respondido or 8 in respondido else False
        self.ids.clantecedentes.strikethrough = True if 20 in respondido else False

    def next(self):
        np1 = min(len(set(respondido) & set(range(9, 14))), 3)
        np2 = min(len(set(respondido) & set(range(26, 38))), 2)
        if {0, 2, 7, 8}.issubset(respondido) and set(respondido) & set(range(15, 26)) and np1 == 3 and np2 == 2:
            sm.current = 'ef'
        else:
            self.erro()

    def erro(self):
        # self.add_widget(self.ids.errado)
        print("lembra de ajeitar depois")
        sm.current = 'ef'


class ExameFisico(Screen):
    def on_pre_enter(self, *args):
        global em_partida
        em_partida = True

    def verexame(self, sistema):
        exames = ["Inspeção:", "Ausculta Cardiovascular:", "Ausculta Respiratória:", "Abdome:", "Ausculta abdominal:",
                  "Extremidades:"]
        self.add_widget(self.ids.resultadoef)
        self.ids.textoexame.text = pacienteatual[0][2][sistema - 1]
        self.ids.nomeexame.text = exames[sistema - 1]

    def add_ausculta(self):
        self.add_widget(self.ids.ausculta)

    def add_palpacao(self):
        self.add_widget(self.ids.palpacao)

    pass


class CustomDropDown(DropDown):
    selecionados = []

    def selecionar(self, btn):
        if btn.state == 'normal':
            self.selecionados.remove(btn.text)

        elif btn.state == 'down':
            self.selecionados.append(btn.text)

    def on_dismiss(self):
        ex = str(self.selecionados).replace("'", "")
        sm.get_screen("ec").ids.listaexames.text = str(ex)[1:-1]


class Complementares(Screen):
    background_source = StringProperty()
    def on_pre_enter(self, *args):
        self.remove_widget(self.ids.resultadoec)
        self.background_source = pacienteatual[1]

    def verexames(self, exame):
        exames = ["Hemograma:", "Exames Laboratoriais:", "Exames de Imagem:", "Outros exames:"]
        self.add_widget(self.ids.resultadoec)
        self.ids.textoexame.text = pacienteatual[0][3][exame]
        self.ids.nomeexame.text = exames[exame]

    pass



class Hipoteses(Screen):
    pass


class Tabela(Screen):
    def on_touch_up(self, touch):
        if self.ids.scat.x > 0:
            self.ids.scat.x = 0
        elif self.ids.scat.right < self.width:
            self.ids.scat.right = self.width
        pass

    pass


class Diagnostico(Screen):
    ok = False
    hdum = pacienteatual[0][4][0]
    hddois = pacienteatual[0][4][1]
    hdtres = pacienteatual[0][4][2]
    gabarito = pacienteatual[0][4][3]

    def on_pre_enter(self, *args):
        self.remove_widget(self.ids.tabela)

    def abretabela(self):
        self.add_widget(self.ids.tabela)

    def revelargabarito(self):
        for c in self.ids.btnhd1.children:
            if c.state == "down":
                for k in self.ids.btnhd2.children:
                    if k.state == "down":
                        self.remove_widget(self.ids.btngabarito)
                        self.ids.titgab.color = (28 / 255, 43 / 255, 99 / 255, 1)
                        self.ids.gab.color = (28 / 255, 43 / 255, 99 / 255, 1)
                        self.ok = True
                        break


class Resposta(Screen):
    hdum = pacienteatual[0][4][0]
    hddois = pacienteatual[0][4][1]
    hdtres = pacienteatual[0][4][2]
    gabarito = pacienteatual[0][4][3]
    listahip = [hdum, hddois, hdtres]

    def on_pre_enter(self, *args):
        hdum = pacienteatual[0][4][0]
        hddois = pacienteatual[0][4][1]
        hdtres = pacienteatual[0][4][2]
        self.gabarito = pacienteatual[0][4][3]
        self.listahip = [hdum, hddois, hdtres]
        shuffle(self.listahip)
        print(self.listahip[0])
        self.ids.hip1t.text = self.listahip[0]
        self.ids.hip2t.text = self.listahip[1]
        self.ids.hip3t.text = self.listahip[2]
        self.remove_widget(self.ids.cadernoresposta)
        if not resposta_mostrada:
            self.ids.resparrow.color = (1, 1, 1, 0.5)

    def irplano(self):
        if resposta_mostrada:
            sm.current = "pt"

    def verres(self):
        global resposta_mostrada
        resposta_mostrada = True
        self.add_widget(self.ids.cadernoresposta)
        self.ids.hipresposta.text = self.gabarito
        self.ids.resparrow.color = (1, 1, 1, 1)

    pass


class PlanoTerapeutico(Screen):
    textopt = "E aí, conseguiu acertar o diagnóstico?\nSe quiser saber qual a conduta adequada ou aprofundar" \
              " um pouco mais seus conhecimentos, entre em 'sites.google.com/upe.br/gpeh-fcm' e confira os " \
              "comentários sobre o caso."

    def aprender(self):
        webbrowser.open('http://sites.google.com/upe.br/gpeh-fcm/')
    pass


class SaibaMais(Screen):
    textosaibamais = "Aplicativo desenvolvido por Rafael Monteiro Pereira de Farias, estudante de Medicina da " \
                     "Universidade de Pernambuco (UPE), sob orientação de Dr. Raul Antônio Morais Melo, vinculado ao " \
                     "Programa Institucional de Iniciação em Desenvolvimento Tecnológico e Inovação (PIBITI).\n\nPara" \
                     " dúvidas, sugestões ou comentários, entrar em contato através do instagram: @rafael_monteiro."
    pass


sm.add_widget(Inicio(name='inicio'))
sm.add_widget(PlanoTerapeutico(name='pt'))
sm.add_widget(Niveis(name='niveis'))
sm.add_widget(Resposta(name='resp'))
sm.add_widget(Complementares(name='ec'))
sm.add_widget(Anamnese(name='anm'))
sm.add_widget(Hipoteses(name='hip'))
sm.add_widget(Tabela(name='tab'))
sm.add_widget(ExameFisico(name='ef'))
sm.add_widget(Diagnostico(name='hd'))
sm.add_widget(SaibaMais(name='sbm'))

class MyMainApp(App):
    def build(self):
        return sm


if __name__ == "__main__":
    MyMainApp().run()
