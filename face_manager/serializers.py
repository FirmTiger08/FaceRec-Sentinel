from rest_framework import serializers, viewsets
from .models import Person

class PersonSerializer(serializers.ModelSerializer):
    class Meta:
        model = Person
        fields = ['id', 'name', 'age', 'fun_fact']

class PersonViewSet(viewsets.ReadOnlyModelViewSet):
    """
    API endpoint that allows people to be viewed.
    Used by the Real-time Recognition script.
    """
    queryset = Person.objects.all()
    serializer_class = PersonSerializer
