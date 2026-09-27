import ee

r"""
Módulo de Inicialização do Google Earth Engine - Projeto SAMM

Instruções para a equipe (Ambiente Local):
-------------------------------------------------------------------------
1. Criar e ativar o ambiente virtual (.venv):
   $ python3 -m venv .venv
   $ source .venv/bin/activate        # (Linux/macOS)
   > .venv\Scripts\Activate.ps1       # (Windows PowerShell)

2. Instalar as dependências do projeto:
   $ pip install earthengine-api

3. Autenticação (Apenas na 1ª vez que rodar na sua máquina):
   - Descomente a linha '# ee.Authenticate()' abaixo.
   - Execute o script ($ python3 code.py).
   - Faça login na janela do navegador com sua conta Google autorizada no GCP.
   - Após a confirmação, comente a linha 'ee.Authenticate()' novamente.
-------------------------------------------------------------------------
"""

# ee.Authenticate() # Executar descomentado apenas na 1ª vez para gerar o token OAuth2 local

# Inicializa a API do Earth Engine vinculada ao projeto do Google Cloud (SAMM)
ee.Initialize(project='samm-509820')

# Teste de conexão com a nuvem do Google Earth Engine
print(ee.String('Hello from the Earth Engine servers!').getInfo())