"""SQLAlchemy ORM models.

Importing this package registers every model on ``Base.metadata`` which is what
Alembic autogenerate and ``create_all`` rely on.
"""

from app.models.chunk import Chunk
from app.models.conversation import Conversation
from app.models.document import Document
from app.models.embedding import Embedding
from app.models.message import Message
from app.models.project import Project
from app.models.refresh_token import RefreshToken
from app.models.user import User

__all__ = [
    "Chunk",
    "Conversation",
    "Document",
    "Embedding",
    "Message",
    "Project",
    "RefreshToken",
    "User",
]

# commit 4: the data model — 8 tables that make the world go round

# commit 4: the data model — 8 tables that make the world go round
