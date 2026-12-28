from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

class Settings(BaseSettings):
    database_url : str
    openaq_api_key : str
    jwt_secret: str = "GMAIL.com@2024"
    admin_username: str = "admin"
    admin_password: str = "MaZe"
    model_config = SettingsConfigDict(
        env_file=ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )
    

settings = Settings()