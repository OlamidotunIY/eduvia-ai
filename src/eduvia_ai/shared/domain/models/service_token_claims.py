from pydantic import BaseModel


class ServiceTokenClaims(BaseModel):
    iss: str
    aud: str
    jti: str
    iat: int
    exp: int
