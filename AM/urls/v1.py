from django.urls import path
from AM.views.v1 import AMTaskStatus
from AM.views import v1

app_name = 'AM'

urlpatterns = [
    path("tasks/<uuid:task_id>/", AMTaskStatus.as_view(), name="am-task-status"),
  
    path('reports-vector-embeddings/', v1.ReportsVectorEmbedding.as_view(), name='vector-embedding'),
    path('report-comparison/', v1.ReportsComparison.as_view(), name='report-comparison'),
    path('construct-analysis/', v1.ConstructsAnalysis.as_view(), name='construct-analysis'),
    path('conflict-interest-screening/', v1.ConflictofInterestScreening.as_view(), name='conflict-interest-screening'),
    path('calculate-risk/', v1.CalculateRisks.as_view(), name='calculate-risk'),
    path('vector-comparison/', v1.VectorsComparison.as_view(), name='vector-comparison'),
    path('report-summary/', v1.ReportSummary.as_view(), name='report-summary')
]
