from django.shortcuts import render, redirect, get_object_or_404
from .models import Person
from .scanner import scan_face
from .db_utils import add_to_chroma, delete_from_chroma
from .serializers import PersonSerializer
from rest_framework import viewsets
import subprocess
import os
import sys
from django.shortcuts import render, redirect, get_object_or_404

def index(request):
    """The Command Center Landing Page."""
    stats = {
        'total_subjects': Person.objects.count(),
        'ai_model': 'Facenet512 (CNN)',
        'vector_space': '512-Dimensional',
        'database': 'ChromaDB + SQLite',
        'status': 'OPERATIONAL'
    }
    return render(request, 'face_manager/index.html', {'stats': stats})

def dashboard(request):
    people = Person.objects.all().order_by('-created_at')
    return render(request, 'face_manager/dashboard.html', {'people': people})

def enroll(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        age = request.POST.get('age')
        fun_fact = request.POST.get('fun_fact')

        # 1. Run the Biometric Scanner
        master_vector = scan_face(name)

        if master_vector:
            # 2. Save to Django Database
            person = Person.objects.create(
                name=name,
                age=age,
                fun_fact=fun_fact
            )

            # 3. Store Embedding in ChromaDB linked by Django ID
            add_to_chroma(person.id, master_vector, name)

            return redirect('dashboard')
        else:
            # Handle cancellation
            return render(request, 'face_manager/enroll.html', {'error': 'Enrollment Cancelled'})

    return render(request, 'face_manager/enroll.html')

def delete_person(request, pk):
    if request.method == 'POST':
        person = get_object_or_404(Person, pk=pk)
        # Delete from ChromaDB first
        delete_from_chroma(person.id)
        # Delete from Django
        person.delete()
    return redirect('dashboard')

def launch_recognition(request):
    """
    Spawns the separate recognize.py script. 
    Note: In a real environment, this would be a separate process.
    """
    try:
        # We spawn it as a detached process so it doesn't block Django
        # sys.executable ensures the venv's python is used
        script_path = os.path.join(os.getcwd(), 'recognize.py')
        subprocess.Popen([sys.executable, script_path], creationflags=subprocess.CREATE_NEW_CONSOLE)
        return render(request, 'face_manager/recognition_launched.html')
    except Exception as e:
        return render(request, 'face_manager/dashboard.html', {'error': f'Failed to launch: {e}'})

class PersonViewSet(viewsets.ReadOnlyModelViewSet):
    """
    API endpoint that allows people to be viewed.
    Used by the Real-time Recognition script.
    """
    queryset = Person.objects.all()
    serializer_class = PersonSerializer
