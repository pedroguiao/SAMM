import ee

"""
Módulo de Inicialização do Google Earth Engine.

Este bloco realiza a conexão com a API de nuvem do GEE. A função de 
autenticação deve permanecer comentada após a obtenção do token local.

Note:
    O método `ee.Authenticate()` salva o token OAuth2 no diretório local.
    Descomente-o apenas se o token expirar ou em um novo ambiente de execução.
"""

ee.Authenticate() 
ee.Initialize(project='samm-509820')
print(ee.String('Hello from the Earth Engine servers!').getInfo())