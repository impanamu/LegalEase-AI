from app.db.session import engine
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        print("Database connected successfully!")
        print("Result:", result.scalar())

except SQLAlchemyError as e:
    print("Database connection failed:", e)