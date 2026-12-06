"""
Enterprise Session Manager for Voice Assistant
Handles client sessions, authentication, and resource management
"""

import asyncio
import json
import time
import uuid
import logging
from typing import Dict, Optional, List, Set
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import threading
from concurrent.futures import ThreadPoolExecutor
from fastapi import WebSocket
import weakref

logger = logging.getLogger(__name__)

@dataclass
class SessionMetrics:
    """Metrics for monitoring session performance"""
    total_messages: int = 0
    total_processing_time: float = 0.0
    average_response_time: float = 0.0
    transcription_errors: int = 0
    tts_errors: int = 0
    llm_errors: int = 0
    interruptions: int = 0
    
    def to_dict(self):
        return asdict(self)

@dataclass
class ClientSession:
    """Enhanced client session with enterprise features"""
    client_id: str
    websocket: WebSocket
    chat_history: List[dict]
    is_processing: bool
    created_at: float
    last_activity: float
    cancellation_event: threading.Event
    
    # Enterprise features
    user_id: Optional[str] = None
    session_name: Optional[str] = None
    priority_level: int = 1  # 1=normal, 2=premium, 3=enterprise
    max_concurrent_requests: int = 1
    rate_limit_per_minute: int = 60
    
    # Metrics and monitoring
    metrics: SessionMetrics = None
    
    # Resource management
    current_requests: int = 0
    request_timestamps: List[float] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = SessionMetrics()
        if self.request_timestamps is None:
            self.request_timestamps = []
    
    def to_dict(self):
        return {
            'client_id': self.client_id,
            'user_id': self.user_id,
            'session_name': self.session_name,
            'is_processing': self.is_processing,
            'created_at': self.created_at,
            'last_activity': self.last_activity,
            'message_count': len(self.chat_history) - 1,  # Exclude system message
            'priority_level': self.priority_level,
            'metrics': self.metrics.to_dict(),
            'uptime': time.time() - self.created_at
        }
    
    def can_make_request(self) -> bool:
        """Check if session can make a new request based on rate limits"""
        current_time = time.time()
        
        # Clean old timestamps (older than 1 minute)
        self.request_timestamps = [
            ts for ts in self.request_timestamps 
            if current_time - ts < 60
        ]
        
        # Check rate limit
        if len(self.request_timestamps) >= self.rate_limit_per_minute:
            return False
        
        # Check concurrent requests
        if self.current_requests >= self.max_concurrent_requests:
            return False
        
        return True
    
    def start_request(self):
        """Mark start of a new request"""
        self.request_timestamps.append(time.time())
        self.current_requests += 1
        self.last_activity = time.time()
    
    def end_request(self, processing_time: float = 0.0):
        """Mark end of a request"""
        self.current_requests = max(0, self.current_requests - 1)
        self.metrics.total_messages += 1
        self.metrics.total_processing_time += processing_time
        self.metrics.average_response_time = (
            self.metrics.total_processing_time / self.metrics.total_messages
        )

class SessionManager:
    """Enterprise session manager with advanced features"""
    
    def __init__(self, max_sessions: int = 1000):
        self.sessions: Dict[str, ClientSession] = {}
        self.user_sessions: Dict[str, Set[str]] = {}  # user_id -> set of session_ids
        self.max_sessions = max_sessions
        self.session_locks: Dict[str, asyncio.Lock] = {}
        self.cleanup_interval = 300  # 5 minutes
        self.max_session_age = 3600  # 1 hour
        self.max_idle_time = 1800  # 30 minutes
        
        # Start cleanup task
        self._cleanup_task = None
        self._start_cleanup_task()
    
    def _start_cleanup_task(self):
        """Start the background cleanup task"""
        async def cleanup_loop():
            while True:
                try:
                    await asyncio.sleep(self.cleanup_interval)
                    await self.cleanup_expired_sessions()
                except Exception as e:
                    logger.error(f"Error in cleanup task: {e}")
        
        self._cleanup_task = asyncio.create_task(cleanup_loop())
    
    async def create_session(self, websocket: WebSocket, 
                           user_id: Optional[str] = None,
                           session_name: Optional[str] = None,
                           priority_level: int = 1) -> ClientSession:
        """Create a new client session"""
        
        # Check session limits
        if len(self.sessions) >= self.max_sessions:
            oldest_session = min(self.sessions.values(), key=lambda s: s.created_at)
            await self.terminate_session(oldest_session.client_id, reason="Session limit exceeded")
        
        # Generate unique client ID
        client_id = str(uuid.uuid4())
        
        # Set rate limits based on priority
        rate_limits = {
            1: {"rate_limit": 60, "concurrent": 1},    # Normal
            2: {"rate_limit": 120, "concurrent": 2},   # Premium
            3: {"rate_limit": 300, "concurrent": 5}    # Enterprise
        }
        
        limits = rate_limits.get(priority_level, rate_limits[1])
        
        # Create session
        session = ClientSession(
            client_id=client_id,
            websocket=websocket,
            chat_history=[{
                "role": "system", 
                "content": """You are a professional AI assistant. 
                            You do not have a name yet. If the user asks your name, say: Currently I do not have a name, but you can give me any name you like. If the user gives you a name, accept it and use it for the rest of the conversation.
                            You are helpful, efficient, and provide concise responses. 
                            Keep responses under 3 sentences unless more detail is specifically requested."""
            }],
            is_processing=False,
            created_at=time.time(),
            last_activity=time.time(),
            cancellation_event=threading.Event(),
            user_id=user_id,
            session_name=session_name or f"Session-{client_id[:8]}",
            priority_level=priority_level,
            rate_limit_per_minute=limits["rate_limit"],
            max_concurrent_requests=limits["concurrent"]
        )
        
        # Store session
        self.sessions[client_id] = session
        self.session_locks[client_id] = asyncio.Lock()
        
        # Track user sessions
        if user_id:
            if user_id not in self.user_sessions:
                self.user_sessions[user_id] = set()
            self.user_sessions[user_id].add(client_id)
        
        logger.info(f"Created session {client_id} for user {user_id} with priority {priority_level}")
        return session
    
    async def get_session(self, client_id: str) -> Optional[ClientSession]:
        """Get session by client ID"""
        return self.sessions.get(client_id)
    
    async def get_user_sessions(self, user_id: str) -> List[ClientSession]:
        """Get all sessions for a specific user"""
        session_ids = self.user_sessions.get(user_id, set())
        return [self.sessions[sid] for sid in session_ids if sid in self.sessions]
    
    async def update_session_activity(self, client_id: str):
        """Update last activity timestamp for session"""
        if client_id in self.sessions:
            self.sessions[client_id].last_activity = time.time()
    
    async def terminate_session(self, client_id: str, reason: str = "Normal termination"):
        """Terminate a specific session"""
        if client_id not in self.sessions:
            return False
        
        session = self.sessions[client_id]
        
        # Cancel any ongoing operations
        session.cancellation_event.set()
        
        # Close websocket
        try:
            await session.websocket.close()
        except:
            pass
        
        # Remove from user sessions
        if session.user_id and session.user_id in self.user_sessions:
            self.user_sessions[session.user_id].discard(client_id)
            if not self.user_sessions[session.user_id]:
                del self.user_sessions[session.user_id]
        
        # Remove session
        del self.sessions[client_id]
        if client_id in self.session_locks:
            del self.session_locks[client_id]
        
        logger.info(f"Terminated session {client_id}: {reason}")
        return True
    
    async def terminate_user_sessions(self, user_id: str, reason: str = "User logout"):
        """Terminate all sessions for a specific user"""
        session_ids = list(self.user_sessions.get(user_id, set()))
        for session_id in session_ids:
            await self.terminate_session(session_id, reason)
    
    async def cleanup_expired_sessions(self):
        """Clean up expired and idle sessions"""
        current_time = time.time()
        expired_sessions = []
        
        for client_id, session in self.sessions.items():
            # Check for expired sessions
            if current_time - session.created_at > self.max_session_age:
                expired_sessions.append((client_id, "Session expired (max age)"))
            # Check for idle sessions
            elif current_time - session.last_activity > self.max_idle_time:
                expired_sessions.append((client_id, "Session expired (idle)"))
        
        # Terminate expired sessions
        for client_id, reason in expired_sessions:
            await self.terminate_session(client_id, reason)
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
    
    async def get_session_lock(self, client_id: str) -> asyncio.Lock:
        """Get lock for session-specific operations"""
        return self.session_locks.get(client_id, asyncio.Lock())
    
    def get_session_stats(self) -> dict:
        """Get overall session statistics"""
        current_time = time.time()
        
        stats = {
            "total_active_sessions": len(self.sessions),
            "max_sessions": self.max_sessions,
            "sessions_by_priority": {1: 0, 2: 0, 3: 0},
            "total_users": len(self.user_sessions),
            "average_session_age": 0,
            "total_messages": 0,
            "total_processing_time": 0,
            "active_processing": 0
        }
        
        if self.sessions:
            total_age = 0
            for session in self.sessions.values():
                stats["sessions_by_priority"][session.priority_level] += 1
                total_age += current_time - session.created_at
                stats["total_messages"] += session.metrics.total_messages
                stats["total_processing_time"] += session.metrics.total_processing_time
                if session.is_processing:
                    stats["active_processing"] += 1
            
            stats["average_session_age"] = total_age / len(self.sessions)
        
        return stats
    
    def get_detailed_sessions(self) -> List[dict]:
        """Get detailed information about all active sessions"""
        return [session.to_dict() for session in self.sessions.values()]
    
    async def broadcast_message(self, message: dict, 
                              user_id: Optional[str] = None,
                              priority_filter: Optional[int] = None):
        """Broadcast message to sessions (optionally filtered)"""
        target_sessions = []
        
        if user_id:
            # Broadcast to specific user's sessions
            session_ids = self.user_sessions.get(user_id, set())
            target_sessions = [self.sessions[sid] for sid in session_ids if sid in self.sessions]
        else:
            # Broadcast to all sessions or filtered by priority
            target_sessions = list(self.sessions.values())
            if priority_filter:
                target_sessions = [s for s in target_sessions if s.priority_level >= priority_filter]
        
        # Send message to all target sessions
        failed_sessions = []
        for session in target_sessions:
            try:
                await session.websocket.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send broadcast to {session.client_id}: {e}")
                failed_sessions.append(session.client_id)
        
        # Clean up failed sessions
        for client_id in failed_sessions:
            await self.terminate_session(client_id, "Failed to send broadcast")
        
        return len(target_sessions) - len(failed_sessions)  # Number of successful sends

# Global session manager instance
session_manager = SessionManager()