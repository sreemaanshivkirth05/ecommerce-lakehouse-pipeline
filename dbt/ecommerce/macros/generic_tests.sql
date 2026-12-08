{#
    Generic tests defined locally rather than pulled from dbt_utils.

    The two tests below are the only ones this project needed, and vendoring
    them keeps `dbt deps` - and therefore network access at clone time - out of
    the critical path. Anyone can run this project offline.
#}

{% test accepted_range(model, column_name, min_value=none, max_value=none, inclusive=true) %}
    {#- Fails for rows whose value falls outside [min_value, max_value]. -#}
    {%- set lower = '>=' if inclusive else '>' -%}
    {%- set upper = '<=' if inclusive else '<' -%}

    select *
    from {{ model }}
    where {{ column_name }} is not null
      and not (
        1 = 1
        {% if min_value is not none %} and {{ column_name }} {{ lower }} {{ min_value }} {% endif %}
        {% if max_value is not none %} and {{ column_name }} {{ upper }} {{ max_value }} {% endif %}
      )
{% endtest %}


{% test unique_combination_of_columns(model, combination_of_columns) %}
    {#- Fails when the listed columns do not form a unique key. -#}
    {%- set column_list = combination_of_columns | join(', ') -%}

    select {{ column_list }}, count(*) as duplicate_count
    from {{ model }}
    group by {{ column_list }}
    having count(*) > 1
{% endtest %}
