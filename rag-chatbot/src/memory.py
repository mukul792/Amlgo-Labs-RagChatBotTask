class ChatMemory:
    def __init__(self):
        self.history = []

    def add(self, user, bot):
        self.history.append({
            "user": user,
            "bot": bot
        })

    def get_context(self):
        context = ""
        for h in self.history[-5:]:
            context += f"User: {h['user']}\nAssistant: {h['bot']}\n"
        return context

    def clear(self):
        self.history = []